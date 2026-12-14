"""Portable LV1 -> Gaia -> master table -> PSF -> external predictions -> CSV pipeline.

Run ``euclid-defocus-pipeline --help`` for input/output and predictor contracts.
No predictor is bundled: inference is performed only by the supplied command.
"""

import argparse
import importlib
import os
from pathlib import Path
import subprocess
import shlex
import shutil

import numpy as np
import pandas as pd

FOCUS_TYPES = ('focus', 'finefocus')
STAGES = ('astrometry', 'gaia', 'master', 'export', 'predict', 'combine')


def external_mount_root(path):
    """Accept mount root, or its dbbuilder_raw_data/FLIGHT/LV1 directory."""
    root = Path(path).expanduser().resolve()
    if root.parts[-3:] == ('dbbuilder_raw_data', 'FLIGHT', 'LV1'):
        root = root.parents[2]
    return root


def _script(stage):
    if stage not in ("astrometry", "gaia", "master"):
        raise ValueError(f"Unknown processing stage: {stage}")
    return importlib.import_module(f"._stages.{stage}", __package__)


def _listing(data_root, focus):
    listing = data_root / 'file_listing' / 'full' / f'{focus.capitalize()}_listing.csv'
    if not listing.is_file():
        raise FileNotFoundError(f'Missing LV1 listing: {listing}')
    return listing


def _dataframes(data_root, external_root, focus_types):
    from . import general_tools
    # Do not trust old Dataframes/*.pkl: their lv1_path refers to another machine.
    frames = general_tools.get_dataframes('full', use_cache=False, focus_types=focus_types)
    for focus, df in zip(focus_types, frames):
        general_tools._df_cache['df_full_' + focus] = df
        if focus in focus_types:
            if df.empty:
                raise ValueError(f'Empty LV1 listing for {focus}')
            for path in df['lv1_path'].unique():
                if not Path(path).is_file():
                    raise FileNotFoundError(f'{focus} LV1 image not found: {path}; external root: {external_root}')
    return {focus: general_tools._df_cache['df_full_' + focus] for focus in focus_types}


def _astrometry(focus, df, data_root):
    stage = _script('astrometry')
    dest = data_root / 'Astrometries' / focus
    dest.mkdir(parents=True, exist_ok=True)
    for path in df['lv1_path'].unique():
        result = stage.process_single_image((path, focus, str(dest)))
        if not result['success']:
            raise RuntimeError(f"Astrometry {focus}/{path}: {result['error']}")


def _master(focus, df):
    stage = _script('master')
    for detector in sorted(df['nids_pos'].unique()):
        # Preserve stage's scientific cuts and default crop size.
        _, success, message = stage.process_single_detector(detector, focus, 10, None, 16)
        if not success:
            raise RuntimeError(f'Master table {focus}/{detector}: {message}')


def _master_table(focus, detector, df_index):
    from .image_tools import MasterTableBuilder
    return MasterTableBuilder(type_focus=focus, extended=True).load_table(
        detector_id=detector, df_index=df_index, verbose=False)[0]


def _psf_path(data_root, focus, detector):
    return data_root / 'Euclid_psfs' / focus / f'star_crops_nidspos_{detector}_{focus}.npz'


def _prediction_path(data_root, focus, detector):
    return data_root / 'Spread_predictions' / focus / f'predicted_zernike_coeffs_nidspos_{detector}_{focus}.npz'


def _identity(table, focus, detector):
    if table.empty:
        raise ValueError(f'Empty master table: {focus}/{detector}')
    for field in ('source_id', 'test_id', 'obs_id', 'star_crop'):
        if field not in table:
            raise ValueError(f'Master table {focus}/{detector} missing {field}')
    if table[['source_id', 'test_id', 'obs_id']].isna().any().any():
        raise ValueError(f'Null source/observation IDs: {focus}/{detector}')
    if table.duplicated(['source_id', 'test_id', 'obs_id']).any():
        raise ValueError(f'Duplicate source/observation IDs: {focus}/{detector}')


def _export(data_root, focus, detector, table):
    _identity(table, focus, detector)
    dest = _psf_path(data_root, focus, detector)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Same original master-table row order as process 4; no filtering or sorting.
    np.savez_compressed(dest, star_crops=table['star_crop'].values,
                        teff_closest=table['teff_closest'].values,
                        source_id=table['source_id'].values,
                        test_id=table['test_id'].values,
                        obs_id=table['obs_id'].values)
    return dest


def _validate_psf(data_root, focus, detector, table):
    psf = _psf_path(data_root, focus, detector)
    if not psf.is_file():
        raise FileNotFoundError(f'Missing PSF input for {focus}/{detector}: {psf}')
    with np.load(psf, allow_pickle=True) as payload:
        if 'star_crops' not in payload or len(payload['star_crops']) != len(table):
            raise ValueError(f'{psf}: PSF count differs from master table')
        for key in ('source_id', 'test_id', 'obs_id'):
            if key not in payload or not np.array_equal(payload[key], table[key].to_numpy()):
                raise ValueError(f'{psf}: {key} order differs from master table; re-export PSFs')


def _prediction(data_root, focus, detector, table):
    path = _prediction_path(data_root, focus, detector)
    if not path.is_file():
        raise FileNotFoundError(f'Missing predictor output for {focus}/{detector}: {path}')
    with np.load(path, allow_pickle=False) as payload:
        if 'predicted_coeffs' not in payload:
            raise ValueError(f'{path}: missing predicted_coeffs')
        coeffs = payload['predicted_coeffs']
        if coeffs.ndim != 2 or coeffs.shape[0] != len(table) or coeffs.shape[1] < 3:
            raise ValueError(f'{path}: predicted_coeffs shape {coeffs.shape}; expected ({len(table)}, >=3) in PSF order')
        if not np.issubdtype(coeffs.dtype, np.number) or not np.isfinite(coeffs).all():
            raise ValueError(f'{path}: predicted_coeffs must be finite numeric values')
        for key in ('source_id', 'test_id', 'obs_id'):
            if key in payload and not np.array_equal(payload[key], table[key].to_numpy()):
                raise ValueError(f'{path}: {key} differs from PSF/master-table order')
    return coeffs


def _output_table(table, focus, detector, coeffs):
    # Carry all scalar source metadata, excluding array-valued crops. Positional
    # indexing is deliberate: pandas joins on duplicated source IDs are incorrect.
    columns = [key for key in table if key != 'star_crop' and
               all(np.isscalar(value) or value is None for value in table[key].values)]
    result = table[columns].reset_index(drop=True).copy()
    result.insert(0, 'psf_row', np.arange(len(table)))
    result.insert(0, 'detector_id', detector)
    result.insert(0, 'type_focus', focus)
    for i in range(coeffs.shape[1]):
        result[f'pred_zernike_{i + 2}_norm'] = coeffs[:, i]
    return result


def run(args):
    if 'predict' in args.stages and not args.predictor_command:
        raise ValueError('Prediction requires --predictor-command; no inference implementation is bundled')
    if args.predictor_command and 'predict' in args.stages and not args.predictor_command.strip():
        raise ValueError('Empty --predictor-command')
    root = external_mount_root(args.external_root)
    if not root.is_dir():
        raise FileNotFoundError(f'External LV1 root missing: {root}')
    os.environ['EUCLID_DEFOCUS_FLIGHT_ROOT'] = str(root)
    data_root = Path(args.data_root).expanduser().resolve()
    os.environ['EUCLID_DEFOCUS_DATA'] = str(data_root)
    os.environ['EUCLID_DEFOCUS_LV1'] = str(root / 'dbbuilder_raw_data' / 'FLIGHT' / 'LV1')
    # Package __init__ imports config before console entry points run; refresh
    # only path settings before importing any processing modules.
    from . import config
    config.data_path = str(data_root)
    config.dbbuilder_root_path = str(root)
    config.dbbuilder_path = str(root / 'dbbuilder_raw_data' / 'FLIGHT' / 'LV1')
    config.catalog_path = str(Path(args.catalog_path).expanduser().resolve()) if args.catalog_path else str(root / 'CATALOGS')
    os.environ['EUCLID_DEFOCUS_CATALOGS'] = config.catalog_path
    os.environ['ASTROMETRY_DATA_DIR'] = config.catalog_path
    if 'astrometry' in args.stages and not Path(config.catalog_path).is_dir():
        raise FileNotFoundError(f'Astrometry index directory missing: {config.catalog_path}')
    for focus in args.focus_types:
        _listing(data_root, focus)
    frames = _dataframes(data_root, root, args.focus_types)
    for focus, df in frames.items():
        detectors = sorted(df['nids_pos'].unique())
        if 'astrometry' in args.stages:
            _astrometry(focus, df, data_root)
        if 'gaia' in args.stages:
            stage = _script('gaia')
            for row in df[['lv1_URL', 'lv1_filename', 'lv1_path']].drop_duplicates().itertuples(index=False, name=None):
                success, filename, message = stage.process_single_file(row, focus)
                if not success:
                    raise RuntimeError(f'Gaia {focus}/{filename}: {message}')
        if 'master' in args.stages:
            _master(focus, df)
        if 'export' in args.stages:
            for detector in detectors:
                _export(data_root, focus, detector, _master_table(focus, detector, df))
        if 'predict' in args.stages:
            for detector in detectors:
                table = _master_table(focus, detector, df)
                _identity(table, focus, detector)
                _validate_psf(data_root, focus, detector, table)
            existing = [_prediction_path(data_root, focus, detector) for detector in detectors
                        if _prediction_path(data_root, focus, detector).exists()]
            if existing:
                raise FileExistsError(f'Prediction output already exists; use fresh --data-root for full run: {existing[0]}')
            env = dict(os.environ, EUCLID_DEFOCUS_FOCUS=focus,
                       EUCLID_DEFOCUS_PSF_DIR=str(data_root / 'Euclid_psfs' / focus),
                       EUCLID_DEFOCUS_PREDICTIONS_DIR=str(data_root / 'Spread_predictions' / focus))
            Path(env['EUCLID_DEFOCUS_PREDICTIONS_DIR']).mkdir(parents=True, exist_ok=True)
            # Support ordinary argument quoting, but do not evaluate shell syntax.
            subprocess.run(shlex.split(args.predictor_command), check=True, env=env)
        if 'combine' in args.stages or 'predict' in args.stages:
            tables = []
            dest = data_root / 'Prediction_tables' / focus
            dest.mkdir(parents=True, exist_ok=True)
            for detector in detectors:
                table = _master_table(focus, detector, df)
                _identity(table, focus, detector)
                _validate_psf(data_root, focus, detector, table)
                coeffs = _prediction(data_root, focus, detector, table)
                result = _output_table(table, focus, detector, coeffs)
                result.to_csv(dest / f'predictions_detector_{detector}.csv', index=False)
                tables.append(result)
            pd.concat(tables, ignore_index=True).to_csv(dest / f'predictions_{focus}_combined.csv', index=False)
    if ('combine' in args.stages or 'predict' in args.stages) and len(frames) > 1:
        destination = data_root / 'Prediction_tables' / 'predictions_all_combined.csv'
        header = None
        with destination.open('w', newline='') as target:
            for focus in frames:
                source = data_root / 'Prediction_tables' / focus / f'predictions_{focus}_combined.csv'
                with source.open(newline='') as input_file:
                    current_header = input_file.readline()
                    if header is None:
                        header = current_header
                        target.write(header)
                    elif current_header != header:
                        raise ValueError(f'{source}: columns differ between focus regimes')
                    shutil.copyfileobj(input_file, target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--external-root', required=True,
                        help='Mount/copy parent of dbbuilder_raw_data, or dbbuilder_raw_data/FLIGHT/LV1 itself')
    parser.add_argument('--catalog-path', help='Directory containing astrometry.net index files')
    parser.add_argument('--data-root', required=True,
                        help='Fresh run directory with file_listing/full CSV inputs; outputs go here')
    parser.add_argument('--focus-types', nargs='+', choices=FOCUS_TYPES, default=list(FOCUS_TYPES))
    parser.add_argument('--stages', nargs='+', choices=STAGES, default=list(STAGES),
                        help='Ordered pipeline stages; default: all. combine can run separately on existing outputs')
    parser.add_argument('--predictor-command',
                        help='Trusted executable and arguments (no shell), run once per focus; receives EUCLID_DEFOCUS_FOCUS, '
                             'EUCLID_DEFOCUS_PSF_DIR and EUCLID_DEFOCUS_PREDICTIONS_DIR')
    args = parser.parse_args(argv)
    try:
        run(args)
    except (ValueError, RuntimeError, FileNotFoundError, FileExistsError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'Pipeline failed: {exc}\n')


if __name__ == '__main__':
    main()


from euclid_defocus.general_tools import dfs

for type_focus in ['focus', 'finefocus']:
    df = dfs['full'][type_focus]

    from euclid_defocus import MasterTableBuilder
    builder = MasterTableBuilder(type_focus=type_focus, extended=True)

    for nids_pos in sorted(df['nids_pos'].unique()):

        # Save a table
        master_table, per_obs_row_map, filenames, observation_index_info = builder.save_table(
            df_index=df,
            detector_id=nids_pos,
            filter_mag_max=None,
            # filter_mag_min=14 if type_focus=='focus' else 16,
            filter_mag_min=14,
            crop_size=16,
            verbose=True
        )
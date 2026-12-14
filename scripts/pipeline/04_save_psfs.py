from euclid_defocus.general_tools import dfs
from euclid_defocus.config import data_path
import os ; import numpy as np 

# type_focus = "focus"

# for type_focus in ["finefocus"]:
for type_focus in ["focus", "finefocus"]:
    df = dfs['full'][type_focus]

    from euclid_defocus import MasterTableBuilder
    builder = MasterTableBuilder(type_focus=type_focus, extended=True)

    for nids_pos in sorted(df['nids_pos'].unique()):
        # Or load a previously saved table
        master_table, per_obs_row_map, filenames, observation_index_info = builder.load_table(
            detector_id=nids_pos,
            verbose=False
        )

        # Save master_table star crops and teff_closest as a numpy array
        star_crops_array = master_table['star_crop'].values
        teff_closest_array = master_table['teff_closest'].values
        np.savez_compressed(
            os.path.join(data_path,'Euclid_psfs',type_focus, f'star_crops_nidspos_{nids_pos}_{type_focus}.npz'),
            star_crops=star_crops_array,
            teff_closest=teff_closest_array
        )
        # break

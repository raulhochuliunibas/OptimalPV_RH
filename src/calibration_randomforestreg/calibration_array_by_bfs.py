import os
import sys
from src.calibration_randomforestreg.calibration_class2 import Calibration_Settings, Calibration

if __name__ == '__main__':
    
    slurm_job_id = os.environ.get('SLURM_JOB_ID_ENV', 'unknown')

    if len(sys.argv) > 1:
        bfs_number = int(sys.argv[1])
        preprep_list = [
            Calibration_Settings(
                name_dir_export='calib_all_CH_bfs4',
                # name_preprep_subsen=f'kt{kt_number}',
                # kt_numbers=[kt_number,], 
                name_preprep_subsen=f'bfs{bfs_number}',
                bfs_numbers=[bfs_number,], 
                n_rows_import= None,
                rerun_import_and_preprp_data_TF = True,
                export_gwr_ALL_building_gdf_TF = False,
                slurm_job_id = slurm_job_id,
            ), 
        ]

    else:
        preprep_list = [
            Calibration_Settings(), 
        ]
            
    for sett in preprep_list:
        calib_class = Calibration(sett)
        calib_class.import_and_preprep_data()

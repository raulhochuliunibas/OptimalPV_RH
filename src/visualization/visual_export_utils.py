# python integrated packages
import sys
import os as os
import json
import shutil

# external packages
import polars as pl

# own modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.auxiliary_functions import print_to_logfile
from src.visualization.visual_core import VisualizationCore


class VisualizationExportUtils(VisualizationCore):
    """Non-plot export helpers: copy plot-data files for the static plots, write the HPC cmd file."""

    def export_cmd_GridOptim_parallel_HPC(self, name_dir_export): 

        topo = json.load(open(f'{self.visual_sett.data_path}/pvalloc/{name_dir_export}/topo_egid.json', 'r'))
        topo_df_list = []
        for k,v in topo.items():
            rows = {
                'EGID': k,
                'grid_node': v.get('grid_node'),
            }
            topo_df_list.append(rows)
        topo_df = pl.DataFrame(topo_df_list)

        topo_df = topo_df.group_by('grid_node').agg([
            pl.count('EGID').alias('n_egids_in_node'),
        ])
        topo_df = topo_df.sort('n_egids_in_node', descending=True)
        topo_df = topo_df.with_row_index(
            name="grid_node_idx",
            offset=1
        )

        # create and export txt lines for cmd file (parallelization HPC)
        lines = (
            topo_df
            .select(
                pl.format(
                    "python main_OPTIM_array_LRG.py {}",
                    pl.col("grid_node")
                ).alias("cmd")
            )
            .to_series()
            .to_list()
        )

        with open(f'{self.visual_sett.wd_path}/main_OPTIM_array_LRG_XYh_XcXG.txt', 'w') as f:
            for line in lines:
                f.write(f"{line}\n")


    def export_csvs_for_static_plots(self, file_path_tuple_list=[
        ('pred_npv_inst_by_M', 'npv_df_1.parquet'),
    ], export_dir_path=None):
        # Copy scenario files into one folder as <file>_<scen>.<ext>; parquet files are also written as csv.
        # Each tuple is a path relative to the MC folder of the scenario (MC_subdir_for_plot, e.g. zMC1 or zMC1_OptimExpa).
        # No search elsewhere in the scen folder: sanity_check_byEGID/ holds an npv_df_1 with different NPVs.
        export_dir_path = self.visual_sett.visual_static_export_path if export_dir_path is None else export_dir_path
        os.makedirs(export_dir_path, exist_ok=True)

        for scen in self.visual_sett.pvalloc_scen_list:
            if not self._set_mc_data_path_or_skip(scen):            # no zMC1* folder -> logged SKIP, as in the NPV histogram plot
                continue
            self.get_pvalloc_sett_output(pvalloc_scen_name = scen)
            if not (self.pvalloc_scen.run_pvalloc_mcalgorithm_TF and not self.pvalloc_scen.run_gridoptimized_orderinst_TF and not self.pvalloc_scen.run_gridoptimized_expansion_TF):
                print_to_logfile(f'\tSKIP scen (gridoptimized, not an MC scen): {scen}', self.visual_sett.log_name)
                continue

            for path_tuple in file_path_tuple_list:
                path_tuple  = (path_tuple,) if isinstance(path_tuple, str) else tuple(path_tuple)
                path_origin = os.path.join(self.visual_sett.mc_data_path, *path_tuple)
                if not os.path.isfile(path_origin):
                    raise FileNotFoundError(f'export_csvs_for_static_plots: missing for scen={scen}: {path_origin}')

                file_stem, file_ext = os.path.splitext(os.path.basename(path_origin))
                path_dest = os.path.join(export_dir_path, f'{file_stem}_{scen}{file_ext}')
                shutil.copy2(path_origin, path_dest)
                print_to_logfile(f'\texported {path_dest}', self.visual_sett.log_name)

                if file_ext == '.parquet':
                    path_dest_csv = os.path.join(export_dir_path, f'{file_stem}_{scen}.csv')
                    pl.read_parquet(path_origin).write_csv(path_dest_csv)
                    print_to_logfile(f'\texported {path_dest_csv}', self.visual_sett.log_name)

import sys
import os as os
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List

# own modules
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))   # '..' only reaches paper_publication/, not the repo root that holds src/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.postanalysis.post_utils import calendar_week_to_date
from src.postanalysis.post_worstnode_worstweek import WorstNodes, BatteryBuffer_WorstWeek
from src.postanalysis.post_econ_driven_constrcapa import EconDrivenConstrcapa
from src.postanalysis.post_critical_nodes_details import CriticalNodesDetails
from src.postanalysis.post_example_houses import ExampleHouses


@dataclass
class PostAnalysis_Settings:
    pvalloc_scen_list : List[str]                = field(default_factory=lambda: [])
    pvalloc_exclude_pattern_list : List[str]     = field(default_factory=lambda: [
                                                    '*.txt',
                                                    '*old_vers*',
                                                    '*old*',
                                                    'x_*',
                                                    ])
    pvalloc_include_pattern_list : List[str]      = field(default_factory=lambda: [])
    plot_show: bool                              = True
    save_plot_by_scen_directory: bool            = True


class PostAnalysis(
    CriticalNodesDetails,
    WorstNodes,
    BatteryBuffer_WorstWeek,
    EconDrivenConstrcapa,
    ExampleHouses,
    ):
    def __init__(self, settings: PostAnalysis_Settings,):
        self.settings = settings

        self.data_path               = os.path.join('C:', os.sep, 'Models', 'OptimalPV_RH', 'data')
        self.dir_path_figures        = os.path.join('C:', os.sep, 'Models', 'OptimalPV_RH', 'paper_publication', 'WorkingPaper_v3_OptimalPV_RH', 'figures')
        # self.dir_path_postanalysis   = os.path.join('C:', os.sep, 'Models', 'OptimalPV_RH', 'data', 'postanalysis')   # WPv3: paper exports go to figures/
        self.dir_path_postanalysis   = self.dir_path_figures
        self.dir_path_constrcapa_adj = os.path.join('C:', os.sep, 'Models', 'OptimalPV_RH', 'data', 'postanalysis', 'constracpa_adjustments')   # stays in data/: pvalloc input (CSTRspec_ext_constrcapa_path)
        # self.dir_path_export         = self.dir_path_postanalysis   # WPv3: paper exports go to figures/
        self.dir_path_export         = self.dir_path_figures
        # for dir in [self.dir_path_postanalysis, self.dir_path_constrcapa_adj]:   # WPv3: dir_path_postanalysis is now dir_path_figures
        for dir in [self.dir_path_figures, self.dir_path_constrcapa_adj]:
            os.makedirs(dir, exist_ok=True)

        self.plot_width    = 5
        self.plot_height   = 5
        self.plot_dpi      = 600
        self.line_opacity  = 0.8

        self.example_houses_cache = {}      # scen -> create_example_houses_table of ALL houses, built once by get_example_egid (one pass over topo_time_subdf takes ~1.5 min)


if __name__ == "__main__":
    # Example usage
    settings = PostAnalysis_Settings(
        pvalloc_scen_list=[
            'pvalloc_LRG7_fixpv2023_max_kev',
            # 'pvalloc_LRG7_fixpv2023_max_Bs8p0',
            # 'pvalloc_LRG7_fixpv2023_max_Cs8p8',
            # 'pvalloc_LRG7_fixpv2023_rnd',
        ], 
        plot_show=True,
    )
    assert settings.pvalloc_scen_list, 'set PostAnalysis_Settings.pvalloc_scen_list'
    post_analysis = PostAnalysis(settings)

    n_iter_list = [ 8, 9, 10, 11, 26]

    for scen in settings.pvalloc_scen_list:

        if False: 
            # -- DERIVE NPV based CONSTRUCTION CAPACITY ------------------------------
            # post_analysis.econ_driven_constrcapa_analysis(
            #     scen = scen,
            #     show_export_plots = (False, True),
            #     elecpri_Rp_kWh_base = 31.98,
            #     pvtarif_Rp_kWh_base =  9.03, 
            #     adjustment_tupls = [
            #         ('adj_LRG7__e40pv6',   40.0,    6.0,    0),
            #     ])

            # -- GET INDIVIDUAL VALUES AND DATA ------------------------------
            # example demand table
            skip_rerun = True

            print(f"\n----- Example Houses - get_example_egid for scen: {scen} -----")
            egid_SFH_noHP_med = '406233'     if skip_rerun else post_analysis.get_example_egid(scen = scen, house_type = 'SFH', heatpump = False, mean_type = 'median')
            egid_SFH_noHP_avg = '388863'     if skip_rerun else post_analysis.get_example_egid(scen = scen, house_type = 'SFH', heatpump = False, mean_type = 'average')
            egid_SFH_wiHP_med = '190042718'  if skip_rerun else post_analysis.get_example_egid(scen = scen, house_type = 'SFH', heatpump = True,  mean_type = 'median')
            egid_SFH_wiHP_avg = '190013349'  if skip_rerun else post_analysis.get_example_egid(scen = scen, house_type = 'SFH', heatpump = True,  mean_type = 'average')
            egid_MFH_noHP_med = '405795'     if skip_rerun else post_analysis.get_example_egid(scen = scen, house_type = 'MFH', heatpump = False, mean_type = 'median')
            egid_MFH_noHP_avg = '245054471'  if skip_rerun else post_analysis.get_example_egid(scen = scen, house_type = 'MFH', heatpump = False, mean_type = 'average')
            egid_MFH_wiHP_med = '191470751'  if skip_rerun else post_analysis.get_example_egid(scen = scen, house_type = 'MFH', heatpump = True,  mean_type = 'median')
            egid_MFH_wiHP_avg = '245065718'  if skip_rerun else post_analysis.get_example_egid(scen = scen, house_type = 'MFH', heatpump = True,  mean_type = 'average')  
            
            example_egid_dict = {
                'egid_SFH_noHP_med': egid_SFH_noHP_med, 
                'egid_SFH_wiHP_med': egid_SFH_wiHP_med, 
                'egid_MFH_noHP_med': egid_MFH_noHP_med, 
                'egid_MFH_wiHP_med': egid_MFH_wiHP_med, 
                # 'egid_SFH_noHP_avg': egid_SFH_noHP_avg, 
                # 'egid_SFH_wiHP_avg': egid_SFH_wiHP_avg, 
                # 'egid_MFH_noHP_avg': egid_MFH_noHP_avg, 
                # 'egid_MFH_wiHP_avg': egid_MFH_wiHP_avg, 
            }
            example_egid_list = list(example_egid_dict.values())        
            post_analysis.create_example_houses_table(scen = scen, egid_list = example_egid_list, 
                                                    export_name = f'0_example_houses_table',)
            #     scen = scen,
            #     show_export_plots = (False, True),
            #     elecpri_Rp_kWh_base = 31.98,
            #     pvtarif_Rp_kWh_base =  9.03, 
            #     adjustment_tupls = [
            #         ('adj_LRG7__e40pv6',   40.0,    6.0,    0),
            #     ])

            # post_analysis.demand_freq_TS(scen = scen, egid_list = example_egid_list, 
            #                              export_name = f'0_BU_example_houses_demand_freq_TS_hourly',
            #                              freq = 'hourly', plot_width_func = 4.0, plot_height_func = 4.0,
            #                              )
            post_analysis.demand_freq_TS(scen = scen, egid_list = example_egid_list, 
                                        export_name = f'0_BU_example_houses_demand_freq_TS_daily',
                                        freq = 'daily', plot_width_func = 4.0, plot_height_func = 4.0,
                                        )
            # post_analysis.demand_freq_TS(scen = scen, egid_list = example_egid_list, 
            #                              export_name = f'0_BU_example_houses_demand_freq_TS_weekly',
            #                              freq = 'weekly', plot_width_func = 4.0, plot_height_func = 4.0,
            #                              )



            # -- DEMAND per NODE ------------------------------
            # post_analysis.excfeedin_freq_TS(scen = scen, iter_list = n_iter_list, freq = 'daily' )
            post_analysis.excfeedin_freq_TS(scen = scen, iter_list = n_iter_list, freq = 'weekly', y_range_excess = (0, 675000) ,
                                            plot_width_func = 4.0, plot_height_func = 4.0,
                                            )



            # -- Excess Feedin - WorstNodes ------------------------------
            # post_analysis.excessfeedin_annualTS(scen = scen, n_worstnodes = 5)

            # post_analysis.excessfeedin_worstnodes_bars(scen = scen, n_bars = 20, iter_list = n_iter_list, 
            #                                             plot_width_func = 6, plot_height_func = 10,
            #                                            )
            post_analysis.excessfeedin_worstnodes_bars_joint(scen = scen, n_bars = 20, iter_list = n_iter_list,
                                                            transpose_plot_layout = False, share_value_axis = True,
                                                            plot_width_func = 6, plot_height_func = 4.0,
                                                            )
            # for Paper Section
            post_analysis.excessfeedin_worstnodes_bars_joint(scen = scen, n_bars = 20, iter_list = [ 9, 26],
                                                            export_name = 'excessfeedin_worstnodes_n20_bars_iter_HCstart_LAST',
                                                            transpose_plot_layout = False, share_value_axis = True,
                                                            plot_width_func = 4.0, plot_height_func = 5.0,
                                                            )
            

            
            # post_analysis.excfeedin_freq_TS(scen = scen, iter_list = n_iter_list, freq = 'daily' )
            post_analysis.excfeedin_freq_TS(scen = scen, iter_list = n_iter_list, freq = 'weekly', y_range_excess = (0, 675000) , 
                                            plot_width_func = 4.0, plot_height_func = 4.0,
                                            )

            # # -- Critical Nodes - hours above capacity + house characteristics ------------------------------
            LAST_iter = 26
            crit_nodes_by_iter_LAST = post_analysis.critical_hours_bars(scen = scen, iter_list = [LAST_iter,], n_nodes = 20, vertical_bars = True, 
                                                                        plot_width_func = 5, plot_height_func = 4, 
                                                                        )     # iter_list = None -> latest exported iteration
            for iter_val, crit_nodes in crit_nodes_by_iter_LAST.items():
                post_analysis.critical_nodes_characteristics(scen = scen, iter_val = LAST_iter, critical_nodes = crit_nodes, 
                                            plot_width_func = 4, plot_height_func =4.0,
                                            # plot_width_func = 4, plot_height_func =5.25,
                                            # plot_width_func = 5, plot_height_func =7.0,
                                            # plot_width_func = 3.0, plot_height_func = 5.0,
                                                        )
            HCstart_iter = 9
            crit_nodes_by_iter_HCstart = post_analysis.critical_hours_bars(scen = scen, iter_list = [HCstart_iter,], n_nodes = 20, vertical_bars = True, 
                                                                            plot_width_func = 5, plot_height_func = 4, 
                                                                        )     # iter_list = None -> latest exported iteration
            for iter_val, crit_nodes in crit_nodes_by_iter_HCstart.items():
                post_analysis.critical_nodes_characteristics(scen = scen, iter_val = HCstart_iter, critical_nodes = crit_nodes,
                                            plot_width_func = 4, plot_height_func =4.0,
                                            # plot_width_func = 4, plot_height_func =5.25,
                                            # plot_width_func = 5, plot_height_func =7.0,
                                                        )
        

            # # -- Worst week case - avg excess feed-in per house (final gridnode_df) ------------------------------
            # post_analysis.worstnode_worstweek(
            #     scen = scen,
            #     excess_feedin_pegid = True,
            #     export_name = 'worstnode_worstweek_pegid',
            #     title = 'Avg. Exc. Feedin pHouse (Red: Peak Day)',
            #     plot_width_func = 4, plot_height_func = 4,
            # )
            # post_analysis.hist_avgloss_pEGID(
            #     scen = scen,
            #     title = 'Avg. Excess Feedin pHouse - All Nodes',
            #     export_name = 'hist_avgloss_pEGID',
            #     x_label = 'Excess Feed-in per House in 24h (kWh)',
            #     y_label = 'Frequency (n Nodes)',
            #     plot_width_func = 4, plot_height_func = 4,
            # )
            

        # Battery Buffer - 10 YeaBrs
        date = calendar_week_to_date(2025, 18, 1)
        # post_analysis.maxbatterycap_to_buffer(                    # replaced by maxbatterycap_to_buffer_private + maxbatterycap_DSO_avoid_gridupgrade (also: scen was never passed -> always the default scen)
        #     # start_date = "2025-04-28",
        #     start_date = "2025-07-17",
        #     nodes = ["524", "751", "734", "700", "754"],
        #     # nodes = ["751"],
        #     n_days_buffer = 60,
        # )
        post_analysis.maxbatterycap_to_buffer_private(
            scen = scen,
            node_date_dict = {"524": "2025-07-17", "751": "2025-07-17", "734": "2025-07-17", "700": "2025-07-17", "754": "2025-07-17"},
            iter_list = [9, 26],            # None -> final gridnode_df.parquet
            n_days_buffer = 60,
            export_name = '91_maxbatterycap_to_buffer_private',
        )
        post_analysis.maxbatterycap_DSO_avoid_gridupgrade(
            scen = scen,
            nodes = ["524", "751", "734", "700", "754"],
            iter_list = [9, 26],            # None -> final gridnode_df.parquet
            export_name = '92_maxbatterycap_DSO_avoid_gridupgrade',
        )

    # -- Welfare analysis - NPV based on construction capacity ------------------------------
    # outside the scen loop: compares the reference scenario (BU) with the examined scenarios
    # Discontinued because I will do an aggregated NPV analysis working on aggregated data run by visualization_static.py related functions.
    if False: 
        post_analysis.welfare_across_scen(
            ref_scen = 'pvalloc_LRG7_fixpv2023_max_kev',
            # examined_scen_list = [],          # add B / C scenario folder names here once they are run
            examined_scen_list = [              # B, C (paper MAIN variants); only on HPC so far -> a local run stops here with FileNotFoundError until they are downloaded
                'pvalloc_LRG7_fixpv2023_max_Bs0p8',
                'pvalloc_LRG7_fixpv2023_max_Cs8p8',
            ],
            # x_range = (0, 40),                # Rp/kWh; None = full data range
            plot_width_func = 5, plot_height_func = 4,
        )


    print(f"\n----- End of file: {os.path.basename(__file__)} -----")


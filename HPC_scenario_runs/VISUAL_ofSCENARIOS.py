import os 
import sys


from SCENARIOS import get_subscen_list

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.MAIN_pvallocation_Class import PVAllocScenario_Settings, PVAllocScenario, make_scenario
from src.MAIN_visualization_Class import Visual_Settings, Visualization

# SELECT SUB-SCENARIO TO PLOT --------------------------------------------------------------------------

sub_scen_str = 'LRG'

pvalloc_scen_list = get_subscen_list(sub_scen_str = sub_scen_str, )
scen_to_plot = [scen.name_dir_export for scen in pvalloc_scen_list ]

# ------------------------------------------------------------------------------------------------------


visual_default = Visual_Settings(
        # pvalloc_scen_list              =  scen_to_plot,
        pvalloc_include_pattern_list       = [
            # 'pvalloc_26nbfs_LRG_*', 
            # 'pvalloc_LRG4*', 
            # 'pvalloc_DEV_*', 
            # 'pvalloc_LRG5*', 
            # 'pvalloc_LRG6*', 
            'pvalloc_LRG7*', 
            'pvalloc_XALL7*',
            
                                            ],
    pvalloc_exclude_pattern_list       = [
                                            '*.txt', '*.tar.gz', '*old_vers*',
                                            # '*1hll*',
                                        ],
    save_plot_by_scen_directory        = False,
    # remove_old_plot_scen_directories   = True,
    # remove_old_plots_in_visualization  = True,
    # remove_old_csvs_in_visualization   = True,
    # export_only_agg_comparison_plots   = False,
    # reduce_information_content         = True,

    cut_timeseries_to_zoom_hour        = True,
    add_day_night_HOY_bands            = True,
    default_map_zoom                   = 10,
    default_map_center                 = [47.46, 7.58],
)


if __name__ == "__main__":
    
    visual_class = Visualization(visual_default)

    # visual_class.export_csvs_for_static_plots()     # npv_df_1 per scen -> data/visualization_static_wpaper (parquet + csv)

    # visual_class.plot_ind_hist_postsubsidy_NPV(            # renamed: now also exports the pred_inst csv (<agg_df_name>predinst___<n>scen.csv)
    visual_class.plot_ind_hist_postsubsidy_NPV_agg_predinst(
        agg_df_name = 'plot_agg_hist_postsubsidy_NPV___LRG7261221___',
        # agg_df_name = 'plot_agg_hist_postsubsidy_NPV___LRG7261112___',
        # agg_df_name = 'plot_agg_hist_postsubsidy_NPV___export_plot_data___',
        plot_show = False, plot_export = True)

    visual_class.plot_ind_line_PVproduction(
        agg_df_name = 'plot_agg_line_PVproduction___LRG7261221___',
        # agg_df_name = 'plot_agg_line_PVproduction___LRG7261112___',
        # agg_df_name = 'plot_agg_line_PVproduction___export_plot_data___',
        plot_show = False, plot_export = True)

    visual_class.plot_ALL(
        main_plot_list = [
            # 'plot_ind_line_PVproduction', 
            # 'plot_ind_hist_postsubsidy_NPV_agg_predinst',
            'plot_ind_line_installedCap',
            'plot_ind_hist_contcharact_newinst',
            'plot_ind_bar_catgcharact_newinst',
            'plot_ind_var_summary_stats',
            'plot_ind_hist_NPV_freepartitions',
            # 'plot_ind_hist_postsubsidy_NPV',               # renamed: now also aggregates pred_inst_df
            'plot_ind_hist_postsubsidy_NPV_agg_predinst',
            'plot_ind_map_topo_egid',

        ],
        plot_show = False, plot_export = True)





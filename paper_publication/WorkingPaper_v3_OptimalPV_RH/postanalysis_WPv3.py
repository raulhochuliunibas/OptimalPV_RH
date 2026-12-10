import sys
import os as os
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List

# own modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.postanalysis.post_utils import calendar_week_to_date
from src.postanalysis.post_worstnode_worstweek import WorstNodes, BatteryBuffer_WorstWeek
from src.postanalysis.post_econ_driven_constrcapa import EconDrivenConstrcapa
from src.postanalysis.post_critical_nodes_details import CriticalNodesDetails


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
    EconDrivenConstrcapa
    ):
    def __init__(self, settings: PostAnalysis_Settings,):
        self.settings = settings

        self.data_path               = os.path.join('C:', os.sep, 'Models', 'OptimalPV_RH', 'data')
        self.dir_path_postanalysis   = os.path.join('C:', os.sep, 'Models', 'OptimalPV_RH', 'data', 'postanalysis')
        self.dir_path_constrcapa_adj = os.path.join('C:', os.sep, 'Models', 'OptimalPV_RH', 'data', 'postanalysis', 'constracpa_adjustments')
        self.dir_path_export         = self.dir_path_postanalysis
        for dir in [self.dir_path_postanalysis, self.dir_path_constrcapa_adj]:
            os.makedirs(dir, exist_ok=True)

        self.plot_width    = 5
        self.plot_height   = 5
        self.plot_dpi      = 600
        self.line_opacity  = 0.8


if __name__ == "__main__":

    
    # Example usage
    settings = PostAnalysis_Settings(
        pvalloc_scen_list=['pvalloc_LRG7_fixpv2023_max_kev'],
        plot_show=True,
    )
    assert settings.pvalloc_scen_list, 'set PostAnalysis_Settings.pvalloc_scen_list'
    post_analysis = PostAnalysis(settings)

    n_iter_list = [6, 7, 8, 20]


    for scen in settings.pvalloc_scen_list:
        # -- DERIVE NPV based CONSTRUCTION CAPACITY ------------------------------
        post_analysis.econ_driven_constrcapa_analysis(
            scen = scen,
            show_export_plots = (False, True),
            elecpri_Rp_kWh_base = 31.98,
            pvtarif_Rp_kWh_base =  9.03, 
            adjustment_tupls = [
                ('adj_LRG7__e40pv6',   40.0,    6.0,    0),

            ])

        # -- Excess Feedin - WorstNodes ------------------------------
        post_analysis.excessfeedin_annualTS(scen = scen, n_worstnodes = 5)
        post_analysis.excessfeedin_worstnodes_bars(scen = scen, n_bars = 20, iter_list = n_iter_list, 
                                                    plot_width_func = 6, plot_height_func = 10, 
                                                   ) 
        post_analysis.excfeedin_freq_TS(scen = scen, iter_list = n_iter_list, freq = 'weekly' )
        post_analysis.excfeedin_freq_TS(scen = scen, iter_list = n_iter_list, freq = 'daily' )

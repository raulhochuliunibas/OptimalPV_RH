import sys
import os as os
import numpy as np
import polars as pl
import pandas as pd
import geopandas as gpd
import sqlite3
import copy
import itertools
import time 
import datetime
import seaborn as sns
import glob
import shutil
import joblib
import json
import plotly.graph_objects as go
import plotly.express as px

from plotly.subplots import make_subplots
from scipy.optimize import curve_fit
from scipy import optimize
from scipy.stats import skew, kurtosis
from scipy.stats import pearson3

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import GridSearchCV  
from sklearn.model_selection import cross_val_score, KFold
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error

from shapely.geometry import Point
from shapely.ops import unary_union
from dataclasses import dataclass, field
from typing_extensions import List, Dict, Tuple

# own modules (calibration_class2: import_and_preprep_data() calls the methods of the data aggregation)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.MAIN_data_aggregation import DataAggScenario, DataAggScenario_Settings
from src.auxiliary_functions import chapter_to_logfile


@dataclass
class Calibration_Settings:
    # DEFAULT SETTINGS --------------------------------------------------- 
    name_dir_export: str                    = 'calib_mini_debug'
    name_preprep_subsen: str                = 'preprep_class_default_sett'
    name_calib_subscen: str                 = 'calib_class_default_sett'
    scicore_concat_data_path: str           = None
    slurm_job_id: str                       = '9999'


    kt_numbers: List[int]                    = field(default_factory=lambda: [
        # 1, 2, 3, 4, 5, 6, 7, 89, 10, 11, 12, 13, 
        # 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 
        ]
        )                               # list of cantons to be considered, 0 used for NON canton-selection, selecting only certain individual municipalities
    bfs_numbers: List[int]                   = field(default_factory=lambda: [
        # 2883,
        # 2546,  # Grenchen

        # subest in n_rows solkat subset 
        1201, 1205, 96, 1033, 4237, 4239, 
        # 96, 1033, 4237, 4239, 1201, 1205, 1218, 1207
        ])                                      
    
    rerun_import_and_preprp_data_TF: bool           = True
    export_gwr_ALL_building_gdf_TF: bool            = False
    run_internet_api_calls_TF: bool                 = False         # import_and_preprep_data() Part A: VESE + ElCom API calls (internet), all of CH, writes to data/input_api + data/input/ElCom_consum_price_api_data. Run once locally, then upload those files to the HPC
    run_offline_preprep_TF: bool                    = True          # import_and_preprep_data() Part B: preprep for bfs_numbers from local files only (no internet), the part the HPC array tasks run
    api_pvtarif_year_range: Tuple[int,int]          = (2015, 2024)  # years requested from the VESE pvtarif API in Part A (shared file, also read by the pvalloc data aggregation -> keep its years)
    api_elcom_year_range: Tuple[int,int]            = (2022, 2025)  # years requested from the ElCom API in Part A (same as DataAggScenario_Settings.ELCOM_year_range)

    run_concatenate_preprep_data_TF: bool           = True
    concat_bfs_subsample: bool                      = False
    run_approach1_fit_optim_costfunction_TF: bool   = True  
    run_approach2_regression_instsize_TF: bool      = True
    run_appr2_random_forest_reg_TF: bool            = True


    pvinst_pvtrif_elecpri_range_minmax:Tuple[int,int]   = (2018, 2023)                             # min and max year of PV installation to be considered 
    pvinst_capacity_minmax:Tuple[float,float]           = (4, 50)                             # min and max capacity (in kWp) of PV installation to be considered
    elecpri_pvtarif_year: int                           = 2023                                    # year of electricity prices and pv tariffs to be considered for npv calculations

    reg2_random_forest_reg_settings: Dict = field(default_factory=lambda: {
        'run_ML_rfr_TF': True,
        'comment_settings_RandomForestRegressor()': 
        """
            n_estimators:       Defines the number of decision trees in the Random Forest.
            random_state=0:     Ensures the randomness in model training is controlled for reproducibility.
            oob_score=True:     Enables out-of-bag scoring which evaluates the model's performance using data 
                                not seen by individual trees during training
            max_depth:          The maximum depth of the tree. If None, then nodes are expanded until all 
                                leaves are pure or until all leaves contain less than min_samples_split 
                                samples
        """,
        'reg2_rfrname_dfsuffix_dicts': {
            'mod1': {
                'rfr_mod_name': '_rfr1', 
                'df_suffix': '',

                'random_state':         None,    # default: None  # | None,    
                'n_jobs':               -1,      # default: None  # | -1,  
                'cross_validation':     None, 
                'n_estimators':         [100, ]  ,    # default: 100   # | 1,       
                'min_samples_split':    [20, ]    ,    # default: 2     # | 1000,    
                'max_depth':            [10, ]   ,    # default: None  # | 3,       

                'kWp_segments': [(None, None)],
                }, 
            }
    })
    opt1_kWp_optimization_subs_settings: Dict = field(default_factory=lambda: {
        'no_subs': {
            'opt_suffix': 'opt_s0-00', 
            'inst_subsidy': 0.0,
        },
    })




    # settings from DATA_AGGREGATION ---------------------------------------------------
    # new ones
    n_rows_import: int                       = None                        # not used in calibration_class2 (data aggregation reads the split input files)
    SOLKAT_PV_buffer_size: int               = 20                          # buffer size in meters for the GWR selection   # not used in calibration_class2
    
    # existing ones
    if True: 
        GWR_building_cols: List[str]    = field(default_factory=lambda: ['EGID', 'GDEKT', 'GGDENR', 'GKODE', 'GKODN', 'GKSCE',
                                                'GSTAT', 'GKAT', 'GKLAS', 'GBAUJ', 'GBAUM', 'GBAUP', 'GABBJ',
                                                'GANZWHG',
                                                'GWAERZH1', 'GENH1', 'GWAERSCEH1', 'GWAERDATH1',
                                                # 'GWAERZH2', 'GENH2', 'GWAERSCEH2', 'GWAERDATH2',
                                                'GEBF', 'GAREA'])
        GWR_dwelling_cols: List[str]    = field(default_factory=lambda: ['EGID', 'EWID', 'WAZIM', 'WAREA', ])
        GWR_GSTAT: List[str]            = field(default_factory=lambda: [
                                                '1001', # GSTAT - 1001: in planing
                                                '1002', # GSTAT - 1002: construction right granted 
                                                '1003', # GSTAT - 1003: in construction
                                                '1004', # GSTAT - 1004: fully constructed, existing buildings
                                                ])                                 
        GWR_GKLAS: List[str]            = field(default_factory=lambda: [
                                                '1110', # GKLAS - 1110: only 1 living space per building
                                                '1121', # GKLAS - 1121: Double-, row houses with each appartment (living unit) having it's own roof;
                                                '1122', # GKLAS - 1122: Buildings with three or more appartments
                                                '1276', # GKLAS - 1276: structure for animal keeping (most likely still one owner)
                                                '1278', # GKLAS - 1278: structure for agricultural use (not anmial or plant keeping use, e.g. barns, machinery storage, silos),
                                                ])
        GWR_GBAUJ_minmax: List[int]     = field(default_factory=lambda: [1920, 2022])                       # GBAUJ_minmax: range of years of construction
        GWR_AREtypology : Dict          = field(default_factory=lambda:  {
                                                'Urban': [1, 2, 4, ],
                                                'Suburban': [3, 5, 6 ], 
                                                'Rural': [7, 8,],                        
                                                # 1 - big centers   # https://map.geo.admin.ch/#/map?lang=en&center=2611872.51,1270543.42&z=3.703&topic=ech&layers=ch.swisstopo.zeitreihen@year=1864,f;ch.bfs.gebaeude_wohnungs_register,f;ch.bav.haltestellen-oev,f;ch.swisstopo.swisstlm3d-wanderwege,f;ch.vbs.schiessanzeigen,f;ch.astra.wanderland-sperrungen_umleitungen,f;ch.are.gemeindetypen;ch.swisstopo.swissboundaries3d-kanton-flaeche.fill&bgLayer=ch.swisstopo.pixelkarte-farbe            # '1' - big centers => URBAN
                                                # 2 - secondary centers of big centers  => URBAN 
                                                # 3 - crown big centers => SEMI-URBAN
                                                # 4 - medium centers => 
                                                # 5 - crown medium centers =>
                                                # 6 - small centers => 
                                                # 7 - peri-urban rural communes => RURAL
                                                # 8 - agricultural communes => RURAL
                                                # 9 - tourist communes => RURAL
        })
        GWR_SFHMFHtypology: Dict       = field(default_factory=lambda: {
                                                'SFH': ['1110', ], 
                                                'MFH': ['1121', '1122', '1276', '1278', ],
        })
        GWR_SFHMFH_outsample_proxy:str = 'MFH'
        SOLKAT_GWR_EGID_buffer_size: int = 10                          # buffer size in meters for the GWR selection
        
        SOLKAT_extend_dfuid_for_missing_EGIDs_to_be_unique: bool = False
        SOLKAT_cols_adjust_for_missEGIDs_to_solkat: List[str] = field(default_factory=lambda: ['FLAECHE', 'STROMERTRAG', 'GSTRAHLUNG', 'MSTRAHLUNG' ])
        DEMAND_input_data_source: str = 'SwissStore'#    # "NETFLEX"  OR "SwissStore"
        
        # * not used settings *
        # GWR_DEMAND_proxy: str           = 'GAREA'
        # GWR_GWAERZH: List[str]          = field(default_factory=lambda: ['7410', '7411',])                       # GWAERZH - 7410: heat pumpt for 1 building, 7411: heat pump for multiple buildings
        # SOLKAT_col_partition_union: str = 'SB_UUID'                   # column name used for the union of partitions
        # SOLKAT_test_loop_optim_buff_size_TF: bool = False
        # SOLKAT_test_loop_optim_buff_arang: List[float] = field(default_factory=lambda: [0, 10, 0.1])


    # settings from PVALLOCATION --------------------------------------------------- 
    # new ones
    topo_df_excl_gwr_cols: List[str] = field(default_factory=lambda: [
        'GKSCE', 'GKODE', 'GKODN', 
        ])
    topo_df_excl_solkat_cols: List[str] = field(default_factory=lambda: [
        'SB_UUID', 'SB_OBJEKTART', 'SB_DATUM_ERSTELLUNG', 'SB_DATUM_AENDERUNG', 'KLASSE', 
        'WAERMEERTRAG', 'DUSCHGAENGE', 'DG_HEIZUNG', 'DG_WAERMEBEDARF', 'BEDARF_WARMWASSER', 
        'BEDARF_HEIZUNG', 'FLAECHE_KOLLEKTOREN', 'VOLUMEN_SPEICHER',
    ])
    topo_df_excl_pv_cols: List[str] = field(default_factory=lambda: [
        'Address', 'PostCode', 'Municipality', 'Canton', 'MainCategory',
        'SubCategory', 'PlantCategory',
    ])


    # existing ones
    if True:
        # # PART I: settings for alloc_initialization --------------------
        GWRspec_solkat_max_n_partitions: int                = 20          # larger number of partitions make all combos of roof partitions practically impossible to calculate
        GWRspec_solkat_area_per_EGID_range: List[int]       = field(default_factory=lambda: [2, 600])  # for 100kWp inst, need 500m2 roof area => just above the threshold for residential subsidies KLEIV, below 2m2 too small to mount installations
        GWRspec_building_cols: List[str]                    = field(default_factory=lambda: [
                                                                'EGID', 'GDEKT', 'GGDENR', 'GKODE', 'GKODN', 'GKSCE', 
                                                                'GSTAT', 'GKAT', 'GKLAS', 'GBAUJ', 'GBAUM', 'GBAUP', 'GABBJ',
                                                                'GANZWHG',
                                                                'GWAERZH1', 'GENH1', 'GWAERSCEH1', 'GWAERDATH1',
                                                                # 'GWAERZH2', 'GENH2', 'GWAERSCEH2', 'GWAERDATH2',
                                                                'GEBF', 'GAREA'
                                                            ])
        
        GWRspec_dwelling_cols: List[str]                    = field(default_factory=list)
        GWRspec_swstore_demand_cols: List[str]              = field(default_factory=lambda: ['ARE_typ', 'sfhmfh_typ', 'arch_typ', 'demand_elec_pGAREA'])
        GWRspec_DEMAND_proxy: str                           = 'GAREA'
        # gwr topo_egid selection
        GWRspec_GSTAT: List[str]                            = field(default_factory=lambda: [
                                                                    '1001', # GSTAT - 1001: in planing
                                                                    '1002', # GSTAT - 1002: construction right granted 
                                                                    '1003', # GSTAT - 1003: in construction
                                                                    '1004', # GSTAT - 1004: fully constructed, existing buildings
                                                                    ])    
        GWRspec_GKLAS: List[str]                            = field(default_factory=lambda: [
                                                                    '1110', # GKLAS - 1110: only 1 living space per building
                                                                    '1121', # GKLAS - 1121: Double-, row houses with each appartment (living unit) having it's own roof;
                                                                    '1122', # GKLAS - 1122: Buildings with three or more appartments
                                                                    # '1276', # GKLAS - 1276: structure for animal keeping (most likely still one owner)
                                                                    # '1278', # GKLAS - 1278: structure for agricultural use (not anmial or plant keeping use, e.g. barns, machinery storage, silos),
                                                                    ])
        GWRspec_GBAUJ_minmax: List[int]                     = field(default_factory=lambda: [1920, 2022])           
        

        # weather_specs
        WEAspec_meteo_col_dir_radiation: str                = 'Basel Direct Shortwave Radiation'
        WEAspec_meteo_col_diff_radiation: str               = 'Basel Diffuse Shortwave Radiation'
        WEAspec_meteo_col_temperature: str                  = 'Basel Temperature [2 m elevation corrected]'
        WEAspec_weather_year: int                           = 2022
        WEAspec_radiation_to_pvprod_method: str             = 'dfuid_ind'
        # WEAspec_rad_rel_loc_max_by: str                     = 'dfuid_specific'
        # WEAspec_flat_direct_rad_factor: int                 = 1
        # WEAspec_flat_diffuse_rad_factor: int                = 1

        # # constr_capacity_specs
        # CSTRspec_iter_time_unit: str                        = 'year'   # month, year
        # CSTRspec_ann_capacity_growth: float                 = 0.15
        # CSTRspec_constr_capa_overshoot_fact: int            = 1
        # CSTRspec_month_constr_capa_tuples: List[tuple]      = field(default_factory=lambda: [
        #                                                         (1,  0.04), 
        #                                                         (2,  0.04), 
        #                                                         (3,  0.04), 
        #                                                         (4,  0.06),
        #                                                         (5,  0.06), 
        #                                                         (6,  0.06), 
        #                                                         (7,  0.1), 
        #                                                         (8,  0.1),
        #                                                         (9,  0.1), 
        #                                                         (10, 0.1), 
        #                                                         (11, 0.14), 
        #                                                         (12, 0.16)
        #                                                     ])
        
        # tech_economic_specs
        TECspec_self_consumption_ifapplicable: float            = 1.0
        TECspec_interest_rate: float                            = 0.01
        # TECspec_pvtarif_year: int                               = 2022
        TECspec_pvtarif_col: List[str]                          = field(default_factory=lambda: ['energy1', ])  # 'energy1', 'eco1'
        TECspec_generic_pvtarif_Rp_kWh: float                   = None 
        TECspec_pvprod_calc_method: str                         = 'method2.2'
        TECspec_panel_efficiency: float                         = 0.21
        TECspec_inverter_efficiency: int                        = 0.8
        # TECspec_elecpri_year: int                               = 2022
        TECspec_elecpri_category: str                           = 'H4'
        TECspec_invst_maturity: int                             = 25
        TECspec_kWpeak_per_m2: float                            = 0.2
        TECspec_share_roof_area_available: float                = 0.7
        TECspec_max_distance_m_for_EGID_node_matching: float    = 0
        TECspec_kW_range_for_pvinst_cost_estim: List[int]       = field(default_factory=lambda: [0, 61])
        TECspec_estim_pvinst_cost_correctionfactor: float       = 1
        TECspec_opt_max_flaeche_factor: float                   = 1.5
        TECspec_add_heatpump_demand_TF: bool                    = True   
        TECspec_heatpump_months_factor: List[tuple]             = field(default_factory=lambda: [
                                                                (10, 1.0 ),
                                                                (11, 1.0 ), 
                                                                (12, 1.0 ), 
                                                                (1 , 1.0 ), 
                                                                (2 , 1.0 ), 
                                                                (3 , 1.0 ), 
                                                                (4 , 1.0 ), 
                                                                (5 , 1.0 ), 
                                                                (6 , 1.0 ), 
                                                                (7 , 1.0 ), 
                                                                (8 , 1.0 ), 
                                                                (9 , 1.0 )  
                                                                ])
        # panel_efficiency_specs
        PEFspec_variable_panel_efficiency_TF: bool              = True
        PEFspec_summer_months: List[int]                        = field(default_factory=lambda: [6, 7, 8, 9])
        PEFspec_hotsummer_hours: List[int]                      = field(default_factory=lambda: [11, 12, 13, 14, 15, 16, 17])
        PEFspec_hot_hours_discount: float                       = 0.1
        
        # # sanitycheck_summary_byEGID_specs
        # CHECKspec_egid_list: List[str]                          = field(default_factory=lambda: [])
        #                                                         #     '391292', '390601', '2347595', '401781',  # single roof houses in Aesch, Ettingen
        #                                                         #     '391263', '245057295', '401753',  # houses with built pv in Aesch, Ettingen
        #                                                         #     '245054165', '245054166', '245054175', '245060521', # EGID selection of neighborhood within Aesch to analyse closer
        #                                                         #     '391253', '391255', '391257', '391258', '391262',
        #                                                         #     '391263', '391289', '391290', '391291', '391292',
        #                                                         #     '245057295', '245057294', '245011456', '391379', '391377'
        #                                                         # ])
        # CHECKspec_n_EGIDs_of_alloc_algorithm: int               = 20
        # CHECKspec_n_iterations_before_sanitycheck: int          = 1

        # # PART II: settings for MC algorithm --------------------
        # MCspec_montecarlo_iterations_fordev_sequentially: int        = 1
        # MCspec_fresh_initial_files: List[str]                       = field(default_factory=lambda: [
        #                                                                 'topo_egid.json', 'trange_prediction.parquet',# 'gridprem_ts.parquet', 
        #                                                                 'constrcapa.parquet', # 'dsonodes_df.parquet'
        #                                                             ])
        # MCspec_keep_files_month_iter_TF: bool                       = True
        # MCspec_keep_files_month_iter_max: int                       = 9999999999
        # MCspec_keep_files_month_iter_list: List[str]                = field(default_factory=lambda: [
        #                                                                 'topo_egid.json', 'npv_df.parquet', 'pred_inst_df.parquet', 'gridprem_ts.parquet'
        #                                                             ])

        # algorithm_specs
        ALGOspec_inst_selection_method: str                         = 'random'          # 'random', max_npv', 'prob_weighted_npv'
        ALGOspec_rand_seed: bool                                    = None
        ALGOspec_while_inst_counter_max: int                        = 5000
        ALGOspec_topo_subdf_partitioner: int                        = 250  # 9999999
        ALGOspec_npv_update_groupby_cols_topo_aggdf: List[str]      = field(default_factory=lambda: [
                                                                        'EGID', 'df_uid', 'grid_node', 'bfs', 'GKLAS', 'GAREA', 'sfhmfh_typ', 'demand_arch_typ', 'inst_TF', 'info_source',
                                                                        'pvid', 'pvtarif_Rp_kWh', 'elecpri_Rp_kWh', 'FLAECHE', 'FLAECH_angletilt', 'AUSRICHTUNG', 
                                                                        'NEIGUNG', 'STROMERTRAG'
                                                                    ])
        ALGOspec_npv_update_agg_cols_topo_aggdf: Dict[str, str]     = field(default_factory=lambda: {
                                                                        'pvprod_kW': 'sum', 'demand_kW': 'sum', 'selfconsum_kW': 'sum', 'netdemand_kW': 'sum',
                                                                        'netfeedin_kW': 'sum', 'econ_inc_chf': 'sum', 'econ_spend_chf': 'sum'
                                                                    })
        ALGOspec_adjust_existing_pvdf_pvprod_bypartition_TF: bool   = False
        ALGOspec_adjust_existing_pvdf_capa_topartition: str         = 'capa_no_adj_pvprod_no_adj'     
                                                                        # 'capa_no_adj_pvprod_no_adj',              : assigns df_uid_winst to topo in (df_uid, dfuidPower) - tuples, to be easily accessed later, pvprod_kW is not altered at all.
                                                                        # 'capa_roundup_pvprod_no_adj'              : assigns df_uid_w_inst to topo, based on pv_df TotalPower value (rounded up), pvprod_kW remains "untouched" and is still equivalent to production potential per roof partition
                                                                        # 'capa_roundup_pvprod_adjusted' - ATTENTION: will activate an if statement which will adjust pvprod_kW in topo_time_subdfs, so no longer pure production potential per roof partition
                                                                        # 'capa_no_adj_pvprod_adjusted' - ATTENTION: will activate an if statement which will adjust pvprod_kW in topo_time_subdfs, so no longer pure production potential per roof partition
        ALGOspec_pvinst_option_to_EGID: str                         = 'max_dfuid_EGIDcombos'    # 'EGIDitercombos_maxdfuid' / 'EGIDoptimal__partial_dfuid'

        ALGOspec_constr_capa_overshoot_fact: float                  = 1
        ALGOspec_subselec_filter_criteria: str                      = None  # 'southfacing_1spec' / 'eastwestfacing_3spec' / 'southwestfacing_2spec'
        ALGOspec_drop_cols_topo_time_subdf_list: List[str]          = field(default_factory=lambda: [
                                                                        'index', 'timestamp', 'rad_direct', 'rad_diffuse', 'temperature', 
                                                                        'A_PARAM', 'B_PARAM', 'C_PARAM', 'mean_top_radiation', 
                                                                        'radiation_rel_locmax'])
        
        ALGOspec_reinstall_inst_EGID_pvdf_for_check_TF :bool        = False  # True: will reinstall the dfuid_winst to EGIDs that already have a inst in reality in pv_df to check accuracy of allocation kWp estimates
        ALGOspec_pvinst_size_calculation: str                       = 'npv_optimized'   # 'inst_full_partition' / 'npv_optimized'
        
        ALGOspec_tweak_constr_capacity_fact: float                  = 1
        ALGOspec_tweak_npv_calc: float                              = 1
        ALGOspec_tweak_npv_excl_elec_demand: bool                   = True
        ALGOspec_tweak_gridnode_df_prod_demand_fact: float          = 1
        ALGOspec_tweak_demand_profile: float                        = 1.8

        # # dsonodes_ts_specs
        # GRIDspec_flat_profile_demand_dict: Dict                     = field(default_factory=lambda: {
        #                                                                 '_window1':{'t': [6,21],  'demand_share': 0.9}, 
        #                                                                 '_window2':{'t': [22, 5], 'demand_share': 0.1},
        #                                                                 })
        # GRIDspec_flat_profile_demand_total_EGID: float              = 4500
        # GRIDspec_flat_profile_demand_type_col: set                  = 'MFH_swstore'  # 'flat' / 'MFH_swstore' / 'outtopo_demand_zero'

        # # gridprem_adjustment_specs
        # GRIDspec_tier_description: str                              = 'tier_level: (voltage_threshold, gridprem_Rp_kWh)'
        # GRIDspec_power_factor: float                                = 1
        # GRIDspec_perf_factor_1kVA_to_XkW: float                     = 0.8
        # GRIDspec_colnames: List[str]                                = field(default_factory=lambda: ['tier_level', 'used_node_capa_rate', 'gridprem_Rp_kWh'])
        # GRIDspec_tiers: Dict[int, List[float]]                      = field(default_factory=lambda: {
        #                                                             1: [0.7, 1], 2: [0.8, 3], 3: [0.85, 5], 
        #                                                             4: [0.9, 7], 5: [0.95, 15], 6: [1, 100]
        #                                                             })
        

class Calibration:
    def __init__(self, settings: Calibration_Settings):
        self.sett = settings
        
        # SETUP --------------------
        self.sett.wd_path = os.getcwd()
        self.sett.data_path = os.path.join(self.sett.wd_path, 'data')
        self.sett.split_data_path = os.path.join(self.sett.data_path, 'input_split_data_geometry')
        # self.sett.preprep_import_path = os.path.join(self.sett.data_path, 'preprep', self.sett.name_dir_preprep_import)
        self.sett.calib_path = os.path.join(self.sett.data_path, 'calibration')
        self.sett.calib_scen_path = os.path.join(self.sett.calib_path, self.sett.name_dir_export)
        self.sett.calib_scen_preprep_path = os.path.join(self.sett.calib_scen_path, 'preprep_data')
        self.sett.subscen_preprep_time_log_path = f'{self.sett.calib_scen_preprep_path}/{self.sett.name_preprep_subsen}_DEFAULT_log.txt'

        
        os.makedirs(self.sett.calib_path, exist_ok=True)
        os.makedirs(self.sett.calib_scen_path, exist_ok=True)

        print(f'{30*"="}\n  START CALIBRATION: {self.sett.name_dir_export}\n  > name_preprep_subsen: {self.sett.name_preprep_subsen}\n  > name_calib_subscen: {self.sett.name_calib_subscen}\n{30*"="}\n')


        # bfs numbers selection
        gm_shp_gdf = gpd.read_file(f'{self.sett.data_path}/input/swissboundaries3d_2023-01_2056_5728.shp', layer ='swissBOUNDARIES3D_1_4_TLM_HOHEITSGEBIET')
        gm_shp_gdf = gm_shp_gdf.drop(columns = ['UUID', 'DATUM_AEND', 'DATUM_ERST'])
        gm_shp_gdf = gm_shp_gdf.loc[gm_shp_gdf['KANTONSNUM'].notna()]
        gm_shp_gdf['KANTONSNUM'] = gm_shp_gdf['KANTONSNUM'].astype(int)
        gm_shp_gdf['BFS_NUMMER'] = gm_shp_gdf['BFS_NUMMER'].astype(str)

        gm_shp_gdf['BFS_NUMMER_int'] = gm_shp_gdf['BFS_NUMMER'].astype(int)
        gm_shp_gdf = gm_shp_gdf.loc[gm_shp_gdf['BFS_NUMMER_int'] < 9000].copy()
        gm_shp_gdf.crs = 'EPSG:2056'

        if False: 
            bfs_list_all = gm_shp_gdf['BFS_NUMMER'].unique().tolist()
            with open(f'{os.getcwd()}/calib_ary_bfs_launch_{len(bfs_list_all)}nbfs.cmd', 'a') as f:
                for bfs in bfs_list_all:
                    f.write(f'python src/calibration_array_by_bfs.py {bfs}\n')


        if self.sett.kt_numbers != []:
            gm_select_kt = gm_shp_gdf.loc[gm_shp_gdf['KANTONSNUM'].isin(self.sett.kt_numbers),['KANTONSNUM', 'BFS_NUMMER', 'NAME',]]
            self.sett.bfs_numbers = gm_select_kt['BFS_NUMMER'].unique().tolist()
        else:
            self.sett.bfs_numbers = [str(bfs) for bfs in self.sett.bfs_numbers]


    def write_to_logfile(self, str_text, log_time, log_file_path = None):
        if log_file_path is None:
            log_file_path = self.sett.subscen_preprep_time_log_path
        with open(log_file_path, 'a') as f:
            str_to_print = f'{str_text:70}, time: {time.ctime()}, to complete: {round((time.time()-log_time),2)} sec'
            f.write(str_to_print)
            print(str_to_print)
            log_time = time.time()
        return log_time



    def import_and_preprep_data(self,):
        """
        calibration_class2: the data preparation is done by the methods of MAIN_data_aggregation.DataAggScenario, so the calibration
        sample is prepared exactly like the input data of the pv allocation model.
            > Part A (run_internet_api_calls_TF): VESE + ElCom API calls, the only steps that need an internet connection. They query all
              of CH (not only self.sett.bfs_numbers) and write to the shared input folders data/input_api/ and
              data/input/ElCom_consum_price_api_data/. Run once locally, then upload Map_gm_ewr.parquet, pvtarif.parquet and elecpri.parquet
              to the same paths on the HPC.
            > Part B (run_offline_preprep_TF): preprep for self.sett.bfs_numbers from local files only (no internet), the part the HPC
              array tasks run. Outputs are moved to calib_scen_preprep_path with the file names concatenate_prerep_data() expects.
        """
        import_preprep_log_path = f'{self.sett.calib_scen_preprep_path}/1_{self.sett.name_preprep_subsen}_job{self.sett.slurm_job_id}_preprep_InProcess_log.txt'

        os.makedirs(self.sett.calib_scen_preprep_path, exist_ok=True)
        name_preprep_subsen = self.sett.name_preprep_subsen

        log_time = time.time()
        log_time = self.write_to_logfile('\n * import_and_preprep_data()', log_time, log_file_path=import_preprep_log_path)


        start_time = time.time()
        with open(import_preprep_log_path, 'w') as f:
            f.write(f'calibration - prerep_data: {self.sett.name_dir_export}>{self.sett.name_preprep_subsen} \n')
            f.write(f'start time: {time.ctime()} \n\n')

        # log files of the DataAggScenario methods (names without "DEFAULT" / "_finished_", so concatenate_prerep_data() ignores them)
        dataagg_log_name     = f'{self.sett.calib_scen_preprep_path}/{name_preprep_subsen}_dataagg_log.txt'
        dataagg_summary_name = f'{self.sett.calib_scen_preprep_path}/{name_preprep_subsen}_dataagg_summary_log.txt'
        chapter_to_logfile(f'start calibration_class2 data aggregation for: {self.sett.name_dir_export} > {name_preprep_subsen}', dataagg_log_name, overwrite_file=True)
        chapter_to_logfile(f'OptimalPV - Sample Summary of Building Topology (calibration_class2: {name_preprep_subsen})', dataagg_summary_name, overwrite_file=True)


        # PART A: internet API calls ====================
        # all of CH, writes to data/input_api/ (Map_gm_ewr, pvtarif) and data/input/ElCom_consum_price_api_data/ (elecpri),
        # which the pvalloc data aggregation reads as well -> year ranges from api_*_year_range, not from the calibration year range
        if self.sett.run_internet_api_calls_TF:
            dataagg_api = DataAggScenario(DataAggScenario_Settings(
                name_dir_export     = f'{self.sett.name_dir_export}_{name_preprep_subsen}',
                kt_numbers          = [],
                bfs_numbers         = self.sett.bfs_numbers,
                year_range          = list(self.sett.api_pvtarif_year_range),
                ELCOM_year_range    = list(self.sett.api_elcom_year_range),
            ))
            dataagg_api.sett.log_name     = dataagg_log_name
            dataagg_api.sett.summary_name = dataagg_summary_name

            # order as in DataAggScenario.run_data_agg(): api_pvtarif_data() reads the Map_gm_ewr.parquet written by api_pvtarif_gm_ewr_Mapping()
            for dataagg_method in [
                dataagg_api.api_pvtarif_gm_ewr_Mapping,
                dataagg_api.api_pvtarif_data,
                dataagg_api.api_elcom_elecpri_data,
            ]:
                dataagg_method()
                log_time = self.write_to_logfile(f'\nPart A (internet): {dataagg_method.__name__}, finished', log_time, log_file_path=import_preprep_log_path)


        # PART B: offline preprep for self.sett.bfs_numbers ====================
        if self.sett.run_offline_preprep_TF:

            # data aggregation cuts meteo to pvinst_pvtrif_elecpri_range_minmax (year_range below), approach2 then selects the weather year
            pvinst_yr_min, pvinst_yr_max = self.sett.pvinst_pvtrif_elecpri_range_minmax
            if not (pvinst_yr_min <= self.sett.WEAspec_weather_year <= pvinst_yr_max):
                raise ValueError(f'WEAspec_weather_year {self.sett.WEAspec_weather_year} is outside pvinst_pvtrif_elecpri_range_minmax {self.sett.pvinst_pvtrif_elecpri_range_minmax}, meteo would be empty for the weather year')

            # temp folder per subscenario: the DataAggScenario methods write fixed file names (gwr.parquet, ...) and the HPC array tasks share calib_scen_preprep_path
            dataagg_tmp_path = os.path.join(self.sett.calib_scen_preprep_path, f'tmp_dataagg_{name_preprep_subsen}')
            if os.path.exists(dataagg_tmp_path):
                # left over from a crashed run of this subscenario; the data aggregation globs tranche files in this folder, so old files must not be mixed in
                print(f'remove old temp folder: {dataagg_tmp_path}')
                shutil.rmtree(dataagg_tmp_path)
            os.makedirs(dataagg_tmp_path, exist_ok=True)


            # roof geometries for the selected BFS ------------------------------
            # replaces the default solkat_bsblso_geo.geojson (only BS, BL, SO) of the data aggregation, read via setting SOLKAT_geo_file
            solkat_bfs = pl.read_parquet(f'{self.sett.data_path}/input_split_data_geometry/solkat_pq.parquet', columns=['DF_UID', 'BFS_NUMMER'])
            solkat_bfs = solkat_bfs.filter(pl.col('BFS_NUMMER').is_in(self.sett.bfs_numbers))
            solkat_bfs = solkat_bfs.with_columns(pl.col('DF_UID').cast(pl.Utf8))

            df_uid_sql_str = ','.join([f"'{dfuid}'" for dfuid in solkat_bfs['DF_UID'].to_list()])
            solkat_gpkg_path = os.path.join(self.sett.data_path, 'input', 'solarenergie-eignung-daecher_2056.gpkg', 'SOLKAT_DACH.gpkg')
            solkat_geo_gdf = gpd.read_file(solkat_gpkg_path, sql=f"SELECT * FROM SOLKAT_CH_DACH WHERE DF_UID IN ({df_uid_sql_str})")
            solkat_geo_gdf['DF_UID'] = solkat_geo_gdf['DF_UID'].astype(str)
            solkat_geo_gdf = solkat_geo_gdf[['DF_UID', 'geometry']].merge(solkat_bfs.to_pandas(), how='inner', on='DF_UID')
            solkat_geo_gdf = gpd.GeoDataFrame(solkat_geo_gdf, geometry='geometry')
            solkat_geo_gdf = solkat_geo_gdf.set_crs('EPSG:2056', allow_override=True)

            solkat_geo_path = os.path.join(dataagg_tmp_path, 'solkat_geo.geojson')
            with open(solkat_geo_path, 'w') as f:
                f.write(solkat_geo_gdf.to_json())
            log_time = self.write_to_logfile(f'\nPart B: roof geometries for selected BFS ({solkat_geo_gdf.shape[0]} partitions), finished', log_time, log_file_path=import_preprep_log_path)


            # DataAggScenario with the calibration settings ------------------------------
            dataagg = DataAggScenario(DataAggScenario_Settings(
                name_dir_export     = f'{self.sett.name_dir_export}_{name_preprep_subsen}',
                kt_numbers          = [],                                                   # BFS selection already resolved in __init__
                bfs_numbers         = self.sett.bfs_numbers,
                year_range          = list(self.sett.pvinst_pvtrif_elecpri_range_minmax),   # filters pvtarif and meteo
                split_data_geometry = False,

                GWR_building_cols           = self.sett.GWR_building_cols,
                GWR_dwelling_cols           = self.sett.GWR_dwelling_cols,
                GWR_GSTAT                   = self.sett.GWR_GSTAT,
                GWR_GKLAS                   = self.sett.GWR_GKLAS,
                GWR_GBAUJ_minmax            = self.sett.GWR_GBAUJ_minmax,
                GWR_AREtypology             = self.sett.GWR_AREtypology,
                GWR_SFHMFHtypology          = self.sett.GWR_SFHMFHtypology,
                GWR_SFHMFH_outsample_proxy  = self.sett.GWR_SFHMFH_outsample_proxy,

                SOLKAT_GWR_EGID_buffer_size                         = self.sett.SOLKAT_GWR_EGID_buffer_size,
                SOLKAT_extend_dfuid_for_missing_EGIDs_to_be_unique  = self.sett.SOLKAT_extend_dfuid_for_missing_EGIDs_to_be_unique,
                SOLKAT_cols_adjust_for_missEGIDs_to_solkat          = self.sett.SOLKAT_cols_adjust_for_missEGIDs_to_solkat,
                SOLKAT_geo_file                                     = os.path.relpath(solkat_geo_path, self.sett.data_path),
                DEMAND_input_data_source                            = self.sett.DEMAND_input_data_source,
            ))
            # __init__ sets preprep_path to the shared data/preprep/preprep_scen__temp_to_be_renamed -> collisions between array tasks
            dataagg.sett.preprep_path = dataagg_tmp_path
            dataagg.sett.log_name     = dataagg_log_name
            dataagg.sett.summary_name = dataagg_summary_name


            # data from the earlier API calls (Part A, possibly run on another machine) ------------------------------
            for dataagg_method in [
                dataagg.get_elecpri_earlier_api_import,
                dataagg.get_preprep_data_earlier_api_import,
            ]:
                dataagg_method()
                log_time = self.write_to_logfile(f'\nPart B: {dataagg_method.__name__}, finished', log_time, log_file_path=import_preprep_log_path)

            # check that the API files contain the calibration years (all of CH, not per BFS)
            pvtarif_years = set(pl.read_parquet(f'{dataagg_tmp_path}/pvtarif.parquet')['year'].cast(pl.Utf8).to_list())     # 2 digit years, e.g. '18'
            pvtarif_years_missing = [yr for yr in range(pvinst_yr_min, pvinst_yr_max+1) if str(yr % 100).zfill(2) not in pvtarif_years]
            if pvtarif_years_missing != []:
                raise ValueError(f'data/input_api/pvtarif.parquet has no rows for years {pvtarif_years_missing} of pvinst_pvtrif_elecpri_range_minmax, rerun Part A (run_internet_api_calls_TF) with api_pvtarif_year_range covering them')
            elecpri_years = set(pl.read_parquet(f'{self.sett.data_path}/input/ElCom_consum_price_api_data/elecpri.parquet', columns=['year'])['year'].cast(pl.Int64).to_list())
            if self.sett.elecpri_pvtarif_year not in elecpri_years:
                raise ValueError(f'data/input/ElCom_consum_price_api_data/elecpri.parquet has no rows for elecpri_pvtarif_year {self.sett.elecpri_pvtarif_year}, rerun Part A (run_internet_api_calls_TF) with api_elcom_year_range covering it')


            # local data, spatial mappings, demand, meteo, angle tilt ------------------------------
            # order as in DataAggScenario.run_data_agg(); not called: split_data_geometry (one-off input builder),
            # get_hourly_elecpri_entsoe (hourly prices, not used in the calibration), sql_gwr_ALL_CH_summary (queries all of CH on every call)
            for dataagg_method in [
                dataagg.sql_gwr_data,
                dataagg.preprep_solkat_adjust_for_missing_egids,
                dataagg.preprep_local_data_AND_spatial_mappings,
                dataagg.preprep_data_import_ts_AND_match_households,
                dataagg.preprep_data_import_meteo_data,
                dataagg.extend_data_get_angle_tilt_table,
            ]:
                dataagg_method()
                log_time = self.write_to_logfile(f'\nPart B: {dataagg_method.__name__}, finished', log_time, log_file_path=import_preprep_log_path)


            # HOY weateryear (not produced by the data aggregation, used in approach1 + approach2) --------------------------------
            if True:
                HOY_weatheryear_df = pd.DataFrame({'timestamp': pd.date_range(start=f'{self.sett.WEAspec_weather_year}-01-01 00:00:00',end=f'{self.sett.WEAspec_weather_year}-12-31 23:00:00', freq='h')})
                HOY_weatheryear_df['t'] = HOY_weatheryear_df.index.to_series().apply(lambda idx: f't_{idx + 1}')
                HOY_weatheryear_df['month'] = HOY_weatheryear_df['timestamp'].dt.month
                HOY_weatheryear_df['day'] = HOY_weatheryear_df['timestamp'].dt.day
                HOY_weatheryear_df['hour'] = HOY_weatheryear_df['timestamp'].dt.hour
            HOY_weatheryear_df.to_parquet(f'{self.sett.calib_scen_preprep_path}/{name_preprep_subsen}_HOY_weatheryear_df.parquet', index=False)


            # move outputs to calib_scen_preprep_path, with the names concatenate_prerep_data() expects ====================
            move_pq_list = [    # (data aggregation file, calibration file)
                ('gwr',                         'gwr_pq'),
                ('solkat',                      'solkat_pq'),
                ('solkat_month',                'solkat_month_pq'),
                ('pv',                          'pv_pq'),
                ('Map_egid_pv',                 'Map_egid_pv'),
                ('Map_gm_ewr',                  'Map_gm_ewr'),
                ('elecpri',                     'elecpri'),
                ('pvtarif',                     'pvtarif'),
                ('meteo',                       'meteo'),
                ('angle_tilt_df',               'angle_tilt_df'),
                ('demandtypes_ts',              'demandtypes_ts'),
                ('swstore_arch_typ_factors',    'swstore_arch_typ_factors'),
                ('swstore_arch_typ_master',     'swstore_arch_typ_master'),
            ]
            for dataagg_name, calib_name in move_pq_list:
                os.replace(f'{dataagg_tmp_path}/{dataagg_name}.parquet', f'{self.sett.calib_scen_preprep_path}/{name_preprep_subsen}_{calib_name}.parquet')

            move_gdf_list = ['pv_gdf', 'solkat_gdf', 'gwr_gdf', 'gemeinde_type_gdf', ]
            if self.sett.export_gwr_ALL_building_gdf_TF:
                move_gdf_list = move_gdf_list + ['gwr_all_building_gdf', ]
            for name in move_gdf_list:
                os.replace(f'{dataagg_tmp_path}/{name}.geojson', f'{self.sett.calib_scen_preprep_path}/{name_preprep_subsen}_{name}.geojson')

            # gm_shp_gdf: the data aggregation exports all municipalities of CH -> only the selected BFS, otherwise concatenate_prerep_data() stacks one CH copy per subscenario
            gm_shp_gdf = gpd.read_file(f'{dataagg_tmp_path}/gm_shp_gdf.geojson')
            gm_shp_gdf['BFS_NUMMER'] = gm_shp_gdf['BFS_NUMMER'].astype(int).astype(str)
            gm_shp_gdf = gm_shp_gdf.loc[gm_shp_gdf['BFS_NUMMER'].isin(self.sett.bfs_numbers)].copy()
            with open(f'{self.sett.calib_scen_preprep_path}/{name_preprep_subsen}_gm_shp_gdf.geojson', 'w') as f:
                f.write(gm_shp_gdf.to_json())

            # remaining intermediate files (gwr_all_building_gdf, omitt_*_gdf, gwr_dsonode_gdf, csv files, ...)
            shutil.rmtree(dataagg_tmp_path)
            log_time = self.write_to_logfile('\nPart B: outputs moved to calib_scen_preprep_path, temp folder removed', log_time, log_file_path=import_preprep_log_path)


            end_time = time.time()
            with open(import_preprep_log_path, 'a') as f:
                f.write(f'\n\nend time: {time.ctime()}\n')
                f.write(f'run time prep: {format(str(datetime.timedelta(seconds=end_time - start_time)))} hh:mm:ss\n')

            # import_preprep_log_path = f'{self.sett.calib_scen_preprep_path}/1_{self.sett.name_preprep_subsen}_job{self.sett.slurm_job_id}_preprep_InProcess_log.txt'
            # inside Part B: a run of Part A alone must not mark the subscenario as finished for concatenate_prerep_data()
            finished_prep_log_path = f'{self.sett.calib_scen_preprep_path}/{self.sett.name_preprep_subsen}_job{self.sett.slurm_job_id}_preprep__finished__log.txt'
            if os.path.exists(import_preprep_log_path):
                if os.path.exists(finished_prep_log_path):
                    try:
                        os.remove(finished_prep_log_path)
                    except Exception as e:
                        print(f'Could not remove file: {finished_prep_log_path} because of {e}')
                os.rename(import_preprep_log_path, finished_prep_log_path)

        print('end import_and_preprep_data()')



    def concatenate_prerep_data(self,):
        log_time = time.time()
        concat_time_log_path = f'{self.sett.calib_scen_path}/{self.sett.name_dir_export}_concat_time_log.txt'
        log_time = self.write_to_logfile('\n * concatenate_prerep_data()', log_time= log_time, log_file_path= concat_time_log_path )

        # remove all old concatenated files
        rm_old_files = glob.glob(os.path.join(f'{self.sett.calib_scen_preprep_path}', f'*{self.sett.name_dir_export}*'))
        for path in rm_old_files:
            try: 
                os.remove(path)
            except Exception as e:
                print(f'Could not remove file: {path} because of {e}')
            
        # list of subfiles
        preprep_subscen_paths_raw = glob.glob(os.path.join(f'{self.sett.calib_scen_preprep_path}','*log.txt'))
        preprep_subscen_names = []
        for path in preprep_subscen_paths_raw:
            if 'scicore' in path:
                if 'DEFAULT' in path:
                    preprep_subscen_names.append(path.split('/')[-1].split('_DEFAULT_')[0])
                elif '_finished_' in path: 
                    preprep_subscen_names.append(path.split('/')[-1].split('_job')[0])          
            else: 
                if 'DEFAULT' in path:
                    preprep_subscen_names.append(path.split('\\')[-1].split('_DEFAULT_')[0])
                elif '_finished_' in path: 
                    preprep_subscen_names.append(path.split('\\')[-1].split('_job')[0])          
        preprep_subscen_names = list(set(preprep_subscen_names))


        if self.sett.concat_bfs_subsample: 
            bfs_str_list = [f'bfs{nr}' for nr in self.sett.bfs_numbers]
            preprep_subscen_names = [name for name in preprep_subscen_names if name in bfs_str_list]


        name_list, n_file_list = [],[]
        files_to_select_list = [
            'angle_tilt_df.parquet', 
            'demandtypes_ts.parquet', 
            'elecpri.parquet', 
            'gwr_pq.parquet', 
            'HOY_weatheryear_df.parquet', 
            'Map_egid_pv.parquet', 
            'Map_gm_ewr.parquet', 
            'meteo.parquet', 
            'pvtarif.parquet', 
            'pv_pq.parquet', 
            'solkat_month_pq.parquet', 
            'solkat_pq.parquet', 
            'swstore_arch_typ_factors.parquet', 
            'swstore_arch_typ_master.parquet', 
            
            'gemeinde_type_gdf.geojson', 
            'gm_shp_gdf.geojson', 
            'gwr_gdf.geojson', 
            'pv_gdf.geojson', 
            'solkat_gdf.geojson', 
        ]
    
        for i_name, subscen_name in enumerate(preprep_subscen_names):
            file_list = []
            for file_pattern in files_to_select_list:
                if len(glob.glob(os.path.join(f'{self.sett.calib_scen_preprep_path}',f'{subscen_name}_{file_pattern}'))) == 0:
                    print(f'-> missing file: {subscen_name}_{file_pattern}') if i_name < 50 else None
                else: 
                    file_list.append(glob.glob(os.path.join(f'{self.sett.calib_scen_preprep_path}',f'{subscen_name}_{file_pattern}')))
            
            name_list.append(subscen_name)
            n_file_list.append(len(file_list))
            print(f'{subscen_name:15} n_files:{len(file_list)}') if i_name < 50 else None

        name_nfile_df = pd.DataFrame({'subscen_name': name_list, 'n_files': n_file_list})
        name_for_file_pattern_pick = name_nfile_df.loc[name_nfile_df['n_files'] == name_nfile_df['n_files'].max(), 'subscen_name'].values[0]
        print(f'-> picked: <{name_for_file_pattern_pick}>')

        file_types_paths_raw = glob.glob(os.path.join(f'{self.sett.calib_scen_preprep_path}',f'{name_for_file_pattern_pick}*'))
        file_types_names = [path.split(f'{name_for_file_pattern_pick}_')[-1] for path in file_types_paths_raw if path.split(f'{name_for_file_pattern_pick}')[-1] not in ['_preprep_time_log.txt', '_log.txt',]]
        file_types_names = [ft for ft in file_types_names if ('.parquet' in ft) | ('.geojson' in ft) ]
        
        # skip files not to be concatenated
        single_file_types =  [
            'Map_gm_ewr.parquet',

            'angle_tilt_df.parquet',
            'demandtypes_ts.parquet',
            'HOY_weatheryear_df.parquet', 
            'pvtarif.parquet',
            'gemeinde_type_gdf.geojson',
            'meteo.parquet',
            'swstore_arch_typ_factors.parquet', 
            'swstore_arch_typ_master.parquet', 
                         ]

        # file_type = file_types_names[0]
        for i_ft, file_type in enumerate(file_types_names):
            print(f'\n\n-- {file_type} ------------------')
            df_agg_list = []
            file_type_paths = glob.glob(os.path.join(f'{self.sett.calib_scen_preprep_path}',f'*{file_type}'))

            if file_type in single_file_types: 
                path = file_type_paths[0]
                single_file_path = f'{self.sett.calib_scen_preprep_path}/0_{self.sett.name_dir_export}_{file_type}'
                if os.path.exists(single_file_path):
                    os.remove(single_file_path)
                shutil.copy(path, single_file_path)

            else:
                if '.parquet' in file_type:
                    for path in file_type_paths:
                        df = pl.read_parquet(path) 

                        if file_type == 'solkat_month_pq.parquet':
                            if 'objectid' in df.columns:
                                df = df.drop('objectid')
                        
                        if file_type == 'solkat_pq.parquet':
                            float_cols = [
                                'MSTRAHLUNG', 'GSTRAHLUNG', 'STROMERTRAG', 
                                'STROMERTRAG_SOMMERHALBJAHR', 'STROMERTRAG_WINTERHALBJAHR', ]
                            for col in float_cols:
                                df = df.with_columns([
                                    pl.col(col).cast(pl.Float64)
                                ])
                            if 'DF_UID_solkat' in df.columns: 
                                df = df.drop('DF_UID_solkat')

                        if file_type == 'gwr_pq.parquet':
                            drop_cols = [
                                'index_right',
                                'BFS_NO',
                            ]
                            int_cols  = [
                                'GBAUJ',
                                'ARE_TYP',
                            ]
                            float_cols = [ 
                                'GKODE','GKODN', 
                                'GAREA',
                                'demand_elec_pGAREA', 
                            ]
                            for col in drop_cols:
                                if col in df.columns:
                                    df = df.drop(col)

                            str_cols = [col for col in df.columns if (col not in int_cols) & (col not in float_cols)]
                            for col in str_cols:
                                df = df.with_columns([
                                    pl.col(col).cast(pl.Utf8)
                                ])
                            for col in float_cols:
                                if col in df.columns:
                                    df = df.with_columns([
                                        df[col]
                                        .cast(pl.Utf8)
                                        .str.strip_chars()
                                        .fill_null('0.0')
                                        .replace('', '0.0')
                                        .cast(pl.Float64)
                                        .alias(col)
                                    ])
                            for col in int_cols:
                                if col in df.columns:
                                    # normalize empty/whitespace strings to nulls, then cast safely to Int64
                                    # print(f'col: {col:5}. dtype: {list(df[col])[0]}')
                                    df = df.with_columns([
                                        df[col]
                                        .cast(pl.Utf8)
                                        .str.strip_chars()
                                        .fill_null('0')
                                        .str.replace(r"\.0$", "", literal=False)  # <- regex replace to remove .0 at the end                                        .replace('', '0')
                                        .cast(pl.Int64)
                                        .alias(col)
                                    ])



                        # before appending df -----------------------
                        if df.shape[0] >= 1:
                            df_agg_list.append(df)
                            try:
                                print(f'ftype: {file_type:20} - null_count: {df.null_count().to_numpy().sum():4} - shape: ({df.shape[0]:4},{df.shape[1]:2}) - {path}')
                            except Exception as e:
                                print(e)
                            del df

                    df_agg = pl.concat(df_agg_list)
                    df_agg.write_parquet(os.path.join(f'{self.sett.calib_scen_preprep_path}', f'0_{self.sett.name_dir_export}_{file_type}'))


                elif '.geojson' in file_type:
                    for ip, path in enumerate(file_type_paths):
                        df = gpd.read_file(path)
                        
                        if file_type == 'solkat_gdf.geojson':
                            float_cols = [
                                'MSTRAHLUNG', 'GSTRAHLUNG', 'STROMERTRAG', 
                                'STROMERTRAG_SOMMERHALBJAHR', 'STROMERTRAG_WINTERHALBJAHR', ]
                            for col in float_cols:
                                df[col] = df[col].astype(float)
                            if 'DF_UID_solkat' in df.columns: 
                                df = df.drop(columns=['DF_UID_solkat',])

                        if file_type == 'gwr_gdf.geojson':
                            drop_cols = [
                                'index_right',
                                'BFS_NO',
                            ]
                            int_cols = [
                                'GBAUJ',
                                'ARE_TYP',
                            ]
                            float_cols = [ 
                                'GKODE','GKODN', 
                                'GAREA',
                                'demand_elec_pGAREA', 
                            ]
                            for col in drop_cols:
                                if col in df.columns:
                                    df = df.drop(columns=[col])

                            str_cols = [col for col in df.columns if (col != 'geometry') & (col not in int_cols) & (col not in float_cols)]
                            for col in str_cols:
                                df[col] = df[col].astype(str)
                            # for col in float_cols:
                            #     if df[col].dtype == 'object':
                            #         df.loc[df[col].isnull(), col] = '0.0'
                            #         df.loc[df[col] == '', col] = '0.0'
                            #         df[col] = df[col].astype(float)      
                            for col in float_cols:
                                if col in df.columns:
                                    df[col] = (
                                        df[col]
                                        .astype(str)                        # 1. Cast to string
                                        .str.strip()                        # 2. Strip whitespace
                                        .replace('nan', np.nan)             # 3a. Replace string 'nan' with actual NaN
                                        .replace('', '0.0')                 # 4a. Replace empty string with '0.0'
                                        .fillna('0.0')                      # 3b. Fill NaNs with '0.0'
                                        .astype(float)                      # 5. Cast to float
                                    )
                                    
                            # for col in int_cols:
                            #     if df[col].dtype == 'O':
                            #         df.loc[df[col] == '', col] = '0'
                            #     df[col] = df[col].astype(int)
                            # for col in int_cols:
                            #     if col in df.columns:
                            #         df[col] = (
                            #             df[col]
                            #             .astype(str)                        # 1. Cast to string
                            #             .str.strip()                        # 2. Strip whitespace
                            #             .replace('nan', np.nan)             # 3a. Replace string 'nan' with actual NaN
                            #             .replace(['', '0.0'], '0')          # 4a. Replace '' and '0.0' with '0'
                            #             .fillna('0')                        # 3b. Fill NaNs with '0'
                            #             .astype(int)                        # 5. Cast to int
                            #         )
                            for col in int_cols:
                                if col in df.columns:
                                    df[col] = (
                                        df[col]
                                        .astype(str)                                 # 1. Ensure string type
                                        .str.strip()                                 # 2. Strip whitespace
                                        .str.replace(r"\.0$", "", regex=True)        # 3. Remove trailing .0
                                        .replace(['', 'nan'], '0')                   # 4. Replace blanks/nan with '0'
                                        .fillna('0')                                 # 5. Fill missing with '0'
                                        .astype(int)                                 # 6. Convert to integer
                                    )
                        

                        # remove all date colums for geojson export
                        date_types = ['datetime64[ms]', 'datetime64[ns]', 'datetime64[ms, UTC]', ]
                        any_date_in_df = [True for dt in date_types if dt in df.dtypes.values]
                        if any(any_date_in_df):
                            date_cols = [col for col in df.columns if df[col].dtype in date_types]
                            df[date_cols] = df[date_cols].astype(str)


                        # adjust gm_shp_gdf
                        if 'gm_shp_gdf' in file_type:
                            keep_cols = ['BEZIRKSNUM', 'NAME', 'KANTONSNUM', 'BFS_NUMMER', 'GEM_TEIL', 'GEM_FLAECH', 'geometry']
                            df = df[keep_cols].copy()


                        # check for all-NA values 
                        na_cols = df.columns[df.isnull().all()].tolist()
                        if (ip > 0) & (len(na_cols) > 0):
                            prev_df = df_agg_list[-1]
                            for col in na_cols:
                                prev_type = prev_df[col].dtype
                                df[col] = df[col].astype(prev_type)
                        
                        elif (ip == 0) & (len(na_cols) > 0):
                            for col in na_cols:
                                ip_iter = ip
                                frwrd_dtype = np.nan
                                while (frwrd_dtype == np.nan) & (ip_iter <= len(file_type_paths)-1):
                                    next_df = gpd.read_file(file_type_paths[ip_iter])
                                    if col in next_df.columns:
                                        frwd_dtype = next_df[col].dtype
                                    ip_iter += 1
                                if frwd_dtype != np.nan:
                                    df[col] = df[col].astype(frwd_dtype)
                                    

                        # before appending df -----------------------
                        if df.shape[0] > 0:
                            df_agg_list.append(df)
                            try: 
                                print(f'ftype: {file_type:20} - null_count: {df.isnull().sum().sum():4} - shape: ({df.shape[0]:4},{df.shape[1]:2}) - {path}')

                            except Exception as e: 
                                print(e)
                            del df

                    
                    last_df = df_agg_list[-1]
                    df_agg = gpd.GeoDataFrame(pd.concat(df_agg_list, ignore_index=True), crs = last_df.crs)
                    with open(os.path.join(f'{self.sett.calib_scen_preprep_path}', f'0_{self.sett.name_dir_export}_{file_type}'), 'w') as f:
                        f.write(df_agg.to_json())

            try:
                log_time = self.write_to_logfile(f'exported: ./{self.sett.name_dir_export}_{file_type} (shape: {df_agg.shape})', log_time, log_file_path= concat_time_log_path)
            except Exception as e:
                log_time = self.write_to_logfile(f'exported: ./{self.sett.name_dir_export}_{file_type} (could not get shape because of {e})', log_time, log_file_path= concat_time_log_path)



    def approach1_fit_optim_cost_function(self,):
        approach1_log_path = f'{self.sett.calib_scen_preprep_path}/{self.sett.name_preprep_subsen}_approach1_log.txt'
        start_time = time.time()
        with open(approach1_log_path, 'a') as f:
            f.write(f'start time: {start_time}\n')
        
        # create topo_df =====================================
        if True:
            # import dfs and merge --------------------------------

            if self.sett.scicore_concat_data_path == None: 
                gwr                = pd.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_gwr_pq.parquet'))
                solkat             = pd.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_solkat_pq.parquet'))
                solkat_month       = pd.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_solkat_month_pq.parquet'))
                pv                 = pd.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_pv_pq.parquet'))
                meteo              = pd.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_meteo.parquet'))
                Map_egid_pv        = pl.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_Map_egid_pv.parquet'))
                Map_gm_ewr         = pl.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_Map_gm_ewr.parquet'))
                pvtarif            = pl.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_pvtarif.parquet'))
                elecpri            = pl.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_elecpri.parquet'))
                HOY_weatheryear_df = pl.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_HOY_weatheryear_df.parquet'))
                demandtypes_ts     = pl.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_demandtypes_ts.parquet'))
                angle_tilt_df      = pl.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_angle_tilt_df.parquet'))
                meteo_ts           = pl.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_meteo.parquet'))
                solkat_month       = pl.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_solkat_month_pq.parquet'))
                
                solkat_gdf         = gpd.read_file(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_solkat_gdf.geojson'))
                gwr_gdf            = gpd.read_file(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_gwr_gdf.geojson'))
                # gwr4204_gdf = gpd.read_file(os.path.join(self.sett.calib_scen_preprep_path, f'bfs4204_gwr_gdf.geojson'))
                # gwr4204     = pd.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'bfs4204_gwr_pq.parquet'))
                solkat_gdf.shape
                solkat.shape
                gwr_gdf.shape
                gwr.shape

            else: 
                scicore_path = os.path.join(self.sett.scicore_concat_data_path, self.sett.name_dir_export, 'preprep_data')
                gwr                = pd.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_gwr_pq.parquet'))
                solkat             = pd.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_solkat_pq.parquet'))
                solkat_month       = pd.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_solkat_month_pq.parquet'))
                pv                 = pd.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_pv_pq.parquet'))
                meteo              = pd.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_meteo.parquet'))
                Map_egid_pv        = pl.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_Map_egid_pv.parquet'))
                Map_gm_ewr         = pl.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_Map_gm_ewr.parquet'))
                pvtarif            = pl.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_pvtarif.parquet'))
                elecpri            = pl.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_elecpri.parquet'))
                HOY_weatheryear_df = pl.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_HOY_weatheryear_df.parquet'))
                demandtypes_ts     = pl.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_demandtypes_ts.parquet'))
                angle_tilt_df      = pl.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_angle_tilt_df.parquet'))
                meteo_ts           = pl.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_meteo.parquet'))
                solkat_month       = pl.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_solkat_month_pq.parquet'))


            # GWR -------
            # gwr = pd.read_parquet(f'{self.sett.calib_scen_preprep_path}/gwr_pq.parquet')
            gwr['EGID'] = gwr['EGID'].astype(str)
            gwr.loc[gwr['GBAUJ'] == '', 'GBAUJ'] = 0  # transform GBAUJ to apply filter and transform back
            gwr['GBAUJ'] = gwr['GBAUJ'].astype(int)
            gwr.loc['GBAUJ'] = gwr['GBAUJ'].astype(str)
            # filtering for self.sett.GWR_specs
            gwr = gwr.loc[(gwr['GSTAT'].isin(self.sett.GWRspec_GSTAT)) &
                        (gwr['GKLAS'].isin(self.sett.GWRspec_GKLAS)) 
                        # (gwr['GBAUJ'] >= self.sett.GWRspec_GBAUJ_minmax[0]) &
                        # (gwr['GBAUJ'] <= self.sett.GWRspec_GBAUJ_minmax[1])
                        ].copy()
            # because not all buldings have dwelling information, need to remove dwelling columns and rows again (remove duplicates where 1 building had multiple dwellings)
            gwr.loc[gwr['GAREA'] == '', 'GAREA'] = 0
            gwr['GAREA'] = gwr['GAREA'].astype(float)

            if self.sett.GWRspec_dwelling_cols == []:
                gwr = copy.deepcopy(gwr.loc[:, self.sett.GWRspec_building_cols + self.sett.GWRspec_swstore_demand_cols])
                gwr = gwr.drop_duplicates(subset=['EGID'])
            gwr.rename(columns={'GGDENR': 'BFS_NUMMER'}, inplace=True)  # rename for merge with other dfs
            gwr = gwr.loc[gwr['BFS_NUMMER'].isin(self.sett.bfs_numbers)]
            gwr = copy.deepcopy(gwr)


            # SOLKAT -------
            # solkat = pd.read_parquet(f'{self.sett.calib_scen_preprep_path}/solkat_pq.parquet')

            solkat['EGID'] = solkat['EGID'].fillna('').astype(str)
            solkat['DF_UID'] = solkat['DF_UID'].fillna('').astype(str)
            solkat['DF_NUMMER'] = solkat['DF_NUMMER'].fillna('').astype(str)
            solkat['SB_UUID'] = solkat['SB_UUID'].fillna('').astype(str)
            solkat['FLAECHE'] = solkat['FLAECHE'].fillna(0).astype(float)
            solkat['STROMERTRAG'] = solkat['STROMERTRAG'].fillna(0).astype(float)
            solkat['MSTRAHLUNG'] = solkat['MSTRAHLUNG'].fillna(0).astype(float)
            solkat['GSTRAHLUNG'] = solkat['GSTRAHLUNG'].fillna(0).astype(float)
            solkat['AUSRICHTUNG'] = solkat['AUSRICHTUNG'].astype(int)
            solkat['NEIGUNG'] = solkat['NEIGUNG'].astype(int)

            # remove building with maximal (outlier large) number of partitions => complicates the creation of partition combinations
            solkat['EGID'].value_counts()
            egid_counts = solkat['EGID'].value_counts()
            egids_below_max = list(egid_counts[egid_counts < self.sett.GWRspec_solkat_max_n_partitions].index)
            solkat = solkat.loc[solkat['EGID'].isin(egids_below_max)]

            # remove buildings with a certain roof surface because they are too large to be residential houses
            solkat_area_per_EGID_range = self.sett.GWRspec_solkat_area_per_EGID_range
            if solkat_area_per_EGID_range != []:
                solkat_agg_FLAECH = solkat.groupby('EGID')['FLAECHE'].sum()
                solkat = solkat.merge(solkat_agg_FLAECH, how='left', on='EGID', suffixes=('', '_sum'))
                solkat = solkat.rename(columns={'FLAECHE_sum': 'FLAECHE_total'})
                solkat = solkat.loc[(solkat['FLAECHE_total'] >= solkat_area_per_EGID_range[0]) & 
                                    (solkat['FLAECHE_total'] < solkat_area_per_EGID_range[1])]
                solkat.drop(columns='FLAECHE_total', inplace=True)

            solkat = solkat.loc[solkat['BFS_NUMMER'].isin(self.sett.bfs_numbers)]
            solkat = copy.deepcopy(solkat)


                                                                            
            # PV -------
            # pv = pd.read_parquet(f'{self.sett.calib_scen_preprep_path}/pv_pq.parquet')
            pv['xtf_id'] = pv['xtf_id'].fillna('NA').astype(str)
            pv['TotalPower'] = pv['TotalPower'].fillna(0).astype(float)
            
            # date filter by GWR year range + extra PVINST year range
            pv['BeginningOfOperation'] = pd.to_datetime(pv['BeginningOfOperation'], format='%Y-%m-%d', errors='coerce')
            gbauj_range = [pd.to_datetime(f'{self.sett.GWRspec_GBAUJ_minmax[0]}-01-01'), 
                           pd.to_datetime(f'{self.sett.GWRspec_GBAUJ_minmax[1]}-12-31')]
            pv = pv.loc[(pv['BeginningOfOperation'] >= gbauj_range[0]) & (pv['BeginningOfOperation'] <= gbauj_range[1])]
            
            pvinst_date_range = [pd.to_datetime(f'{self.sett.pvinst_pvtrif_elecpri_range_minmax[0]}-01-01'),
                            pd.to_datetime(f'{self.sett.pvinst_pvtrif_elecpri_range_minmax[1]}-12-31')]
            pv = pv.loc[(pv['BeginningOfOperation'] >= pvinst_date_range[0]) & (pv['BeginningOfOperation'] <= pvinst_date_range[1])]
            pv['BeginningOfOperation'] = pv['BeginningOfOperation'].dt.strftime('%Y-%m-%d')

            # filter by PVINST peak capacity
            pv = pv.loc[(pv['TotalPower'] >= self.sett.pvinst_capacity_minmax[0]) & (pv['TotalPower'] <= self.sett.pvinst_capacity_minmax[1])]

            pv = pv.loc[pv["BFS_NUMMER"].isin(self.sett.bfs_numbers)]
            pv = pv.copy()
          
            
            # METEO -------
            # meteo = pd.read_parquet(f'{self.sett.calib_scen_preprep_path}/meteo.parquet')
            
            meteo_col_dir_radiation =  self.sett.WEAspec_meteo_col_dir_radiation
            meteo_col_diff_radiation = self.sett.WEAspec_meteo_col_diff_radiation
            meteo_col_temperature =    self.sett.WEAspec_meteo_col_temperature
            weater_year =              self.sett.WEAspec_weather_year

            meteo_cols = ['timestamp', meteo_col_dir_radiation, meteo_col_diff_radiation, meteo_col_temperature]
            meteo = meteo.loc[:,meteo_cols]

            # get radiation
            meteo['rad_direct'] = meteo[meteo_col_dir_radiation]
            meteo['rad_diffuse'] = meteo[meteo_col_diff_radiation]
            meteo.drop(columns=[meteo_col_dir_radiation, meteo_col_diff_radiation], inplace=True)

            # get temperature
            meteo['temperature'] = meteo[meteo_col_temperature]
            meteo.drop(columns=meteo_col_temperature, inplace=True)

            start_wy, end_wy = pd.to_datetime(f'{weater_year}-01-01 00:00:00'), pd.to_datetime(f'{weater_year}-12-31 23:00:00')
            meteo = meteo.loc[(meteo['timestamp'] >= start_wy) & (meteo['timestamp'] <= end_wy)]

            meteo['t']= meteo['timestamp'].apply(lambda x: f't_{(x.dayofyear -1) * 24 + x.hour +1}')
            meteo_ts = pl.from_pandas(meteo.copy())

            
            # REST -------
            year_rng = [str(yr) for yr in range(self.sett.pvinst_pvtrif_elecpri_range_minmax[0], self.sett.pvinst_pvtrif_elecpri_range_minmax[1]+1)]
            pvtarif_year_range_list = [str(yr_str) for yr_str in year_rng]    
            elecpri_year_range_list = [int(yr_str) for yr_str in year_rng]


            Map_egid_pv = Map_egid_pv.with_columns([pl.col('xtf_id').cast(pl.Utf8)])
          
            Map_gm_ewr = Map_gm_ewr.with_columns([pl.col('bfs').fill_null(0)])
            Map_gm_ewr = Map_gm_ewr.with_columns([pl.col('bfs').cast(pl.Int64).cast(pl.Utf8)])


            # transform 2 digit to 4 digit year
            pvtarif = pvtarif.with_columns([
                    pl.col('year').cast(pl.Int32).alias('year_int'),
                    pl.lit('19').alias('year_prefix'),  # default 1900s                
                 ])
            pvtarif = pvtarif.with_columns([
                pl.when((pl.col('year_int') < 50) | (pl.col('year_int') >= 0)).then(pl.lit('20')).otherwise(pl.lit('19')).alias('year_prefix')
            ])
            pvtarif = pvtarif.with_columns([
                (pl.col('year_prefix') + pl.col('year')).alias('year')
                ])
            pvtarif = pvtarif.filter(pl.col('year').is_in(pvtarif_year_range_list))

            pvtarif = pvtarif.join(Map_gm_ewr, left_on='nrElcom', right_on='nrElcom', how='inner', suffix='_map_gmewr')
            pvtarif = pvtarif.with_columns([pl.col(self.sett.TECspec_pvtarif_col).replace('', 0).cast(pl.Float64)])

            empty_cols = [col for col in pvtarif.columns if pvtarif[col].is_null().all()]
            pvtarif = pvtarif.select([col for col in pvtarif.columns if col not in empty_cols])
            select_cols = ['nrElcom', 'nomEw', 'year', 'bfs', 'idofs'] + self.sett.TECspec_pvtarif_col
            pvtarif = pvtarif.select(select_cols).clone()
            pvtarif = pvtarif.rename({self.sett.TECspec_pvtarif_col[0]: 'pvtarif_Rp_kWh'})
            pvtarif = pvtarif.select(['nrElcom', 'nomEw', 'year', 'bfs', 'pvtarif_Rp_kWh']).clone()

            # elecpri = pl.read_parquet(f'{self.sett.calib_scen_preprep_path}/elecpri.parquet')
            elecpri = elecpri.filter( ( pl.col('category')== self.sett.TECspec_elecpri_category) &
                                      ( pl.col('year').is_in(elecpri_year_range_list)) )  
                                    #   ( pl.col('year') == self.sett.TECspec_elecpri_year) )
            elecpri = elecpri.with_columns([
                (pl.col('energy') + pl.col('grid') + pl.col('aidfee') + pl.col('taxes') ).alias('elecpri_Rp_kWh'), 
                pl.col('year').cast(pl.Utf8),
            ])
            # elecpri = elecpri.select(['bfs_number', 'year', 'elecpri_Rp_kWh']).clone()
            elecpri = elecpri.filter(pl.col('year') == str(self.sett.elecpri_pvtarif_year)).select(['bfs_number', 'year', 'elecpri_Rp_kWh']).clone()

            
            # METEO -------
            meteo_ts = meteo_ts.with_columns(pl.lit("Basel").alias("meteo_loc"))    
            meteo_ts = meteo_ts.with_columns([
                pl.col('t').str.strip_chars('t_').cast(pl.Int64).alias('t_int'),
            ])
            meteo_ts = meteo_ts.with_columns([
                pl.col("timestamp").dt.month().cast(pl.Int32).alias("month")
            ])



            # SOLKAT MONTH -------
            if 'DF_UID' in solkat_month.columns:
                solkat_month = solkat_month.rename({"DF_UID": "df_uid"})
            if 'MONAT' in solkat_month.columns:
                solkat_month = solkat_month.rename({"MONAT": "month"})            
                       

            # build topo_df --------------------------------
            gwr_pl      = pl.from_pandas(gwr.drop(columns=self.sett.topo_df_excl_gwr_cols))
            solkat_pl   = pl.from_pandas(solkat.drop(columns=self.sett.topo_df_excl_solkat_cols))
            pv_pl       = pl.from_pandas(pv.drop(columns=self.sett.topo_df_excl_pv_cols))
            Map_egid_pv = Map_egid_pv.filter(pl.col('xtf_id').is_in(pv_pl['xtf_id'].implode()))
            solkat_pl   = solkat_pl.rename({"DF_UID": "df_uid"})



            topo_df_join0 = gwr_pl.filter(
                pl.col('EGID').is_in(Map_egid_pv.select('EGID').to_series().implode())
            )
            topo_df_join1 = topo_df_join0.join(solkat_pl, left_on='EGID', right_on='EGID', how='left', suffix='_solkat')
            topo_df_join2 = topo_df_join1.join(Map_egid_pv, left_on='EGID', right_on='EGID', how='left', suffix='_map_egidpv')
            topo_df_join3 = topo_df_join2.join(pv_pl, left_on='xtf_id', right_on='xtf_id', how='left', suffix='_pv')
            topo_df_join4 = topo_df_join3.join(elecpri, left_on='BFS_NUMMER', right_on='bfs_number', how='left', suffix='_elecpri')
            topo_df_join5 = topo_df_join4.join(pvtarif, left_on=['BFS_NUMMER', 'year'],  right_on=['bfs', 'year'], how='left', suffix='_pvtarif')
            topo_df_join5 = topo_df_join5.with_columns(pl.lit("Basel").alias("meteo_loc"))
            topo_df_join6 = topo_df_join5.join(meteo_ts, left_on=['meteo_loc'], right_on=['meteo_loc'], how='left', suffix='_meteo_ts')
            topo_df_join7 = topo_df_join6.join(solkat_month.select(["df_uid", "month", "A_PARAM", "B_PARAM", "C_PARAM"]),
                                                left_on=['df_uid', 'month'], right_on=['df_uid', 'month'], how='left', suffix='_solkat_month')

            topo_df = topo_df_join7.clone()
            # del topo_df_join0, topo_df_join1, topo_df_join2, topo_df_join3, topo_df_join4, topo_df_join5, topo_df_join6, topo_df_join7



            # calculate radiation --------------------------------
            topo_df['A_PARAM'].is_nan().sum()
            topo_df = topo_df.with_columns([
                (
                    pl.col("A_PARAM") * pl.col("rad_direct") +
                    pl.col("B_PARAM") * pl.col("rad_diffuse") +
                    pl.col("C_PARAM")
                ).alias("radiation")
            ])
            # some radiation values are negative, because of the linear transformation with abc parameters. 
            # force all negative values to 0
            topo_df = topo_df.with_columns([
                pl.when((pl.col("rad_direct") == 0) & (pl.col("rad_diffuse") == 0))
                .then(0.0)
                .when(pl.col("radiation") < 0)
                .then(0.0)
                .otherwise(pl.col("radiation"))
                .alias("radiation")
            ])

            # add pannel efficiency --------------------------------
            panel_efficiency   = self.sett.TECspec_panel_efficiency
            summer_months      = self.sett.PEFspec_summer_months
            hotsummer_hours    = self.sett.PEFspec_hotsummer_hours
            hot_hours_discount = self.sett.PEFspec_hot_hours_discount
            hot_hours_in_year = HOY_weatheryear_df.filter(
                pl.col("month").is_in(summer_months) & pl.col("hour").is_in(hotsummer_hours)
            )

            hot_t_set = set(hot_hours_in_year["t"].to_list())

            topo_df = topo_df.with_columns([
                pl.when(pl.col("t").is_in(hot_t_set))
                .then(panel_efficiency * (1 - hot_hours_discount))
                .otherwise(panel_efficiency)
                .alias("panel_efficiency")
            ])

            # attach / calculate demand profiles --------------------------------
            demandtypes_unpivot = demandtypes_ts.unpivot(
                on = ['SFH', 'MFH', ],
                index=['t', 't_int'],  # col that stays unchanged
                value_name='demand_profile',  # name of the column that will hold the values
                variable_name='sfhmfh_typ'  # name of the column that will hold the original column names
            )
            topo_df = topo_df.join(demandtypes_unpivot, on=['t', 'sfhmfh_typ'], how="left")
            topo_df = topo_df.with_columns([
                (pl.col("demand_elec_pGAREA") * pl.col("demand_profile") * pl.col("GAREA") * self.sett.ALGOspec_tweak_demand_profile ).alias("demand_kW")  # convert to kW
            ])





        # optimal inst size (1:1 from update_npv_OPTIMIZED)=====================================
        opt1_kWp_optimization_subs_settings = self.sett.opt1_kWp_optimization_subs_settings
        

        for opt_key, dict_optsett in opt1_kWp_optimization_subs_settings.items():
            egid_list, TotalPower_list, opt_flaeche_list, opt_kwp_list, opt_invest_cost_list, opt_npv_list = [], [], [], [], [], []
            
            # subs_flaeche_list, subs_kwp_list, subs_invest_cost_list, subs_npv_list = [], [], [], []

            for egid in list(topo_df['EGID'].unique()):
                egid_subdf = topo_df.filter(pl.col('EGID') == egid).clone()


                # compute npv of optimized installtion size ----------------------------------------------
                max_stromertrag = egid_subdf['STROMERTRAG'].max()
                if max_stromertrag is not None: 
                    max_dfuid_df = egid_subdf.filter(pl.col('STROMERTRAG') == max_stromertrag).sort(['t_int'], descending=[False,])
                elif max_stromertrag is None:
                    print(f'*** egid {egid} has no STROMERTRAG values, taking first df_uid as fallback ***')
                    df_uid = egid_subdf['df_uid'].unique()[0]
                    max_dfuid_df = egid_subdf.filter(pl.col('df_uid') == df_uid).sort(['t_int'], descending=[False,])

                max_dfuid_df.select(['EGID', 'df_uid', 't_int', 'STROMERTRAG', ])

                # find optimal installation size
                if max_dfuid_df.shape[0] > 0 and max_dfuid_df['FLAECHE'].max() > 0:

                    def initial_sml_get_instcost_interpolate_function(): 

                        # with open(f'{self.sett.name_dir_export_path}/pvinstcost_coefficients.json', 'r') as file:
                        #     pvinstcost_coefficients = json.load(file)
                        # -> 
                        pvinstcost_coefficients = {
                            "params_pkW": [
                                412431.2087276971, 
                                -9.743454474016204, 
                                -9.74564398378032, 
                                -407456.58088694164
                                ], 
                            "params_total": [
                                1193.8440714549947,
                                4860.327566726608, 
                                0.7290762504271993
                                ]}
                        params_pkW = pvinstcost_coefficients['params_pkW']
                        # coefs_total = pvinstcost_coefficients['coefs_total']
                        params_total = pvinstcost_coefficients['params_total']


                        # PV Cost functions --------
                        # Define the interpolation functions using the imported coefficients
                        def func_chf_pkW(x, a, b, c, d):
                            return a +  d*((x ** b) /  (x ** c))
                        def estim_instcost_chfpkW(x):
                            return func_chf_pkW(x, *params_pkW)

                        def func_chf_total(x, a, b, c):
                            return a +  b*(x**c) 
                        def estim_instcost_chftotal(x):
                            return func_chf_total(x, *params_total)
                        
                        return estim_instcost_chfpkW, estim_instcost_chftotal  
                        
                    estim_instcost_chfpkW, estim_instcost_chftotal = initial_sml_get_instcost_interpolate_function()

                    def calculate_npv(flaeche, 
                                    max_dfuid_df, 
                                    estim_instcost_chftotal, 
                                    tweak_denominator=1.0, 
                                    inst_subsidy = dict_optsett['inst_subsidy']):
                        """
                        Calculate NPV for a given FLAECHE value
                        
                        Returns:
                        -------
                        float
                            Net Present Value (NPV) of the installation
                        """
                        # Copy the dataframe to avoid modifying the original
                        df = max_dfuid_df.clone()

                        if self.sett.TECspec_pvprod_calc_method == 'method2.2':
                            # Calculate production with the given FLAECHE
                            df = df.with_columns([
                                ((pl.col("radiation") / 1000) * 
                                pl.col("panel_efficiency") * 
                                self.sett.TECspec_inverter_efficiency * 
                                self.sett.TECspec_share_roof_area_available * 
                                flaeche).alias("pvprod_kW")
                            ])

                            # calc selfconsumption
                            selfconsum_expr = pl.min_horizontal([ pl.col("pvprod_kW"), pl.col("demand_kW") ]) * self.sett.TECspec_self_consumption_ifapplicable

                            df = df.with_columns([  
                                selfconsum_expr.alias("selfconsum_kW"),
                                (pl.col("pvprod_kW") - selfconsum_expr).alias("netfeedin_kW"),
                                (pl.col("demand_kW") - selfconsum_expr).alias("netdemand_kW")
                                ])
                            

                            df = df.with_columns([
                                (pl.col("pvtarif_Rp_kWh") / tweak_denominator).alias("pvtarif_Rp_kWh"),
                            ])
                            # calc economic income and spending
                            if not self.sett.ALGOspec_tweak_npv_excl_elec_demand:

                                df = df.with_columns([
                                    ((pl.col("netfeedin_kW") * pl.col("pvtarif_Rp_kWh")) / 100 + 
                                    (pl.col("selfconsum_kW") * pl.col("elecpri_Rp_kWh")) / 100).alias("econ_inc_chf"),

                                    (
                                    # (pl.col("netfeedin_kW") * pl.col("prem_Rp_kWh")) / 100 + 
                                    (pl.col('demand_kW') * pl.col("elecpri_Rp_kWh")) / 100).alias("econ_spend_chf")
                                    ])
                                
                            else:
                                df = df.with_columns([
                                    ((pl.col("netfeedin_kW") * pl.col("pvtarif_Rp_kWh")) / 100 + 
                                    (pl.col("selfconsum_kW") * pl.col("elecpri_Rp_kWh")) / 100).alias("econ_inc_chf"), 
                                    pl.lit(0).alias("econ_spend_chf")
                                    # ((pl.col("netfeedin_kW") * pl.col("prem_Rp_kWh")) / 100).alias("econ_spend_chf")
                                    ])

                            annual_cashflow = (df["econ_inc_chf"].sum() - df["econ_spend_chf"].sum())

                            # calc inst cost 
                            kWp = flaeche * self.sett.TECspec_kWpeak_per_m2 * self.sett.TECspec_share_roof_area_available
                            installation_cost = estim_instcost_chftotal(kWp)
                            installation_cost = installation_cost * (1 - inst_subsidy)

                            # calc NPV
                            discount_factor = np.array([(1 + self.sett.TECspec_interest_rate)**-i for i in range(1, self.sett.TECspec_invst_maturity + 1)])
                            disc_cashflow = annual_cashflow * np.sum(discount_factor)
                            npv = -installation_cost + disc_cashflow
                            
                            pvprod_kW_sum = df['pvprod_kW'].sum()
                            demand_kW_sum = df['demand_kW'].sum()
                            selfconsum_kW_sum= df['selfconsum_kW'].sum()
                            rest = (installation_cost, disc_cashflow, pvprod_kW_sum, demand_kW_sum, selfconsum_kW_sum)
                            
                            # return npv, installation_cost, disc_cashflow, pvprod_kW_sum, demand_kW_sum, selfconsum_kW_sum
                            return npv, rest

                    def optimize_pv_size(max_dfuid_df, estim_instcost_chftotal, max_flaeche_factor=None):
                        """
                        Find the optimal PV installation size (FLAECHE) that maximizes NPV
                        
                        """
                        def obj_func(flaeche):
                            npv, rest = calculate_npv(flaeche, max_dfuid_df, estim_instcost_chftotal)
                            return -npv  

                        
                        # Set bounds - minimum FLAECHE is 0, maximum is either specified or from the data
                        if max_flaeche_factor is not None:
                            max_flaeche = max(max_dfuid_df['FLAECHE']) * max_flaeche_factor
                        else:
                            max_flaeche = max(max_dfuid_df['FLAECHE'])

                            
                        
                        # Run the optimization
                        result = optimize.minimize_scalar(
                            obj_func,
                            bounds=(0, max_flaeche),
                            method='bounded'
                        )
                        
                        # optimal values
                        optimal_flaeche = result.x
                        optimal_npv = -result.fun
                                                    
                        return optimal_flaeche, optimal_npv


                    # store results ----------------------------------------------
                    egid_list.append(max_dfuid_df['EGID'][0])
                    TotalPower_list.append(max_dfuid_df['TotalPower'][0])

                    opt_flaeche, opt_npv = optimize_pv_size(max_dfuid_df, estim_instcost_chftotal, self.sett.TECspec_opt_max_flaeche_factor)
                    opt_kWpeak = opt_flaeche * self.sett.TECspec_kWpeak_per_m2 * self.sett.TECspec_share_roof_area_available
                    opt_invest_cost = estim_instcost_chftotal(opt_kWpeak)

                    opt_flaeche_list.append(opt_flaeche)
                    opt_kwp_list.append(opt_kWpeak)
                    opt_invest_cost_list.append(opt_invest_cost)
                    opt_npv_list.append(opt_npv)


            # export results =====================================
            df_test_optim = pd.DataFrame({
                'EGID':                                                 egid_list,
                'TotalPower':                                         TotalPower_list,
                f'opt_flaeche{dict_optsett["opt_suffix"]}':             opt_flaeche_list,
                
                f'opt_kWp{dict_optsett["opt_suffix"]}':                 opt_kwp_list,
                f'opt_invest_cost_chf{dict_optsett["opt_suffix"]}':     opt_invest_cost_list,
                f'opt_npv_chf{dict_optsett["opt_suffix"]}':             opt_npv_list,
            })

            df_test_optim.to_csv(f'{self.sett.calib_scen_path}/df_test_optim{dict_optsett["opt_suffix"]}.csv', index=False)
         


    def approach2_regression_instsize(self,):
        approach2_log_path = f'{self.sett.calib_scen_preprep_path}/{self.sett.name_preprep_subsen}_approach2_log.txt'
        start_time = time.time()
        with open(approach2_log_path, 'a') as f:
            f.write(f'start time: {start_time}\n')
        
        # create topo_df =====================================
        if True:
            # import dfs and merge --------------------------------

            if self.sett.scicore_concat_data_path == None: 
                gwr                = pd.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_gwr_pq.parquet'))
                solkat             = pd.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_solkat_pq.parquet'))
                solkat_month       = pd.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_solkat_month_pq.parquet'))
                pv                 = pd.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_pv_pq.parquet'))
                meteo              = pd.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_meteo.parquet'))
                Map_egid_pv        = pl.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_Map_egid_pv.parquet'))
                Map_gm_ewr         = pl.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_Map_gm_ewr.parquet'))
                pvtarif            = pl.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_pvtarif.parquet'))
                elecpri            = pl.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_elecpri.parquet'))
                HOY_weatheryear_df = pl.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_HOY_weatheryear_df.parquet'))
                demandtypes_ts     = pl.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_demandtypes_ts.parquet'))
                angle_tilt_df      = pl.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_angle_tilt_df.parquet'))
                
                # solkat_gdf         = gpd.read_file(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_solkat_gdf.geojson'))
                # gwr_gdf            = gpd.read_file(os.path.join(self.sett.calib_scen_preprep_path, f'0_{self.sett.name_dir_export}_gwr_gdf.geojson'))
                # # gwr4204_gdf = gpd.read_file(os.path.join(self.sett.calib_scen_preprep_path, f'bfs4204_gwr_gdf.geojson'))
                # # gwr4204     = pd.read_parquet(os.path.join(self.sett.calib_scen_preprep_path, f'bfs4204_gwr_pq.parquet'))
                # solkat_gdf.shape
                # solkat.shape
                # gwr_gdf.shape
                # gwr.shape

            else: 
                scicore_path = os.path.join(self.sett.scicore_concat_data_path, self.sett.name_dir_export, 'preprep_data')
                gwr                = pd.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_gwr_pq.parquet'))
                solkat             = pd.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_solkat_pq.parquet'))
                solkat_month       = pd.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_solkat_month_pq.parquet'))
                pv                 = pd.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_pv_pq.parquet'))
                meteo              = pd.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_meteo.parquet'))
                Map_egid_pv        = pl.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_Map_egid_pv.parquet'))
                Map_gm_ewr         = pl.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_Map_gm_ewr.parquet'))
                pvtarif            = pl.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_pvtarif.parquet'))
                elecpri            = pl.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_elecpri.parquet'))
                HOY_weatheryear_df = pl.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_HOY_weatheryear_df.parquet'))
                demandtypes_ts     = pl.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_demandtypes_ts.parquet'))
                angle_tilt_df      = pl.read_parquet(os.path.join(scicore_path, f'0_{self.sett.name_dir_export}_angle_tilt_df.parquet'))



            # GWR -------
            # gwr = pd.read_parquet(f'{self.sett.calib_scen_preprep_path}/gwr_pq.parquet')
            gwr['EGID'] = gwr['EGID'].astype(str)
            gwr.loc[gwr['GBAUJ'] == '', 'GBAUJ'] = 0  # transform GBAUJ to apply filter and transform back
            gwr['GBAUJ'] = gwr['GBAUJ'].astype(int)
            gwr.loc['GBAUJ'] = gwr['GBAUJ'].astype(str)
            # filtering for self.sett.GWR_specs
            gwr = gwr.loc[(gwr['GSTAT'].isin(self.sett.GWRspec_GSTAT)) &
                        (gwr['GKLAS'].isin(self.sett.GWRspec_GKLAS)) 
                        # (gwr['GBAUJ'] >= self.sett.GWRspec_GBAUJ_minmax[0]) &
                        # (gwr['GBAUJ'] <= self.sett.GWRspec_GBAUJ_minmax[1])
                        ].copy()
            # because not all buldings have dwelling information, need to remove dwelling columns and rows again (remove duplicates where 1 building had multiple dwellings)
            gwr.loc[gwr['GAREA'] == '', 'GAREA'] = 0
            gwr['GAREA'] = gwr['GAREA'].astype(float)

            if self.sett.GWRspec_dwelling_cols == []:
                gwr = copy.deepcopy(gwr.loc[:, self.sett.GWRspec_building_cols + self.sett.GWRspec_swstore_demand_cols])
                gwr = gwr.drop_duplicates(subset=['EGID'])
            gwr.rename(columns={'GGDENR': 'BFS_NUMMER'}, inplace=True)  # rename for merge with other dfs
            gwr = gwr.loc[gwr['BFS_NUMMER'].isin(self.sett.bfs_numbers)]
            gwr = copy.deepcopy(gwr)

            gwr['demand_kW'] = gwr['demand_elec_pGAREA'] * gwr['GAREA'] 


            # SOLKAT -------
            # solkat = pd.read_parquet(f'{self.sett.calib_scen_preprep_path}/solkat_pq.parquet')

            solkat['EGID'] = solkat['EGID'].fillna('').astype(str)
            solkat['DF_UID'] = solkat['DF_UID'].fillna('').astype(str)
            solkat['DF_NUMMER'] = solkat['DF_NUMMER'].fillna('').astype(str)
            solkat['SB_UUID'] = solkat['SB_UUID'].fillna('').astype(str)
            solkat['FLAECHE'] = solkat['FLAECHE'].fillna(0).astype(float)
            solkat['STROMERTRAG'] = solkat['STROMERTRAG'].fillna(0).astype(float)
            solkat['MSTRAHLUNG'] = solkat['MSTRAHLUNG'].fillna(0).astype(float)
            solkat['GSTRAHLUNG'] = solkat['GSTRAHLUNG'].fillna(0).astype(float)
            solkat['AUSRICHTUNG'] = solkat['AUSRICHTUNG'].astype(int)
            solkat['NEIGUNG'] = solkat['NEIGUNG'].astype(int)

            # remove building with maximal (outlier large) number of partitions => complicates the creation of partition combinations
            solkat['EGID'].value_counts()
            egid_counts = solkat['EGID'].value_counts()
            egids_below_max = list(egid_counts[egid_counts < self.sett.GWRspec_solkat_max_n_partitions].index)
            solkat = solkat.loc[solkat['EGID'].isin(egids_below_max)]

            # remove buildings with a certain roof surface because they are too large to be residential houses
            solkat_area_per_EGID_range = self.sett.GWRspec_solkat_area_per_EGID_range
            if solkat_area_per_EGID_range != []:
                solkat_agg_FLAECH = solkat.groupby('EGID')['FLAECHE'].sum()
                solkat = solkat.merge(solkat_agg_FLAECH, how='left', on='EGID', suffixes=('', '_sum'))
                solkat = solkat.rename(columns={'FLAECHE_sum': 'FLAECHE_total'})
                solkat = solkat.loc[(solkat['FLAECHE_total'] >= solkat_area_per_EGID_range[0]) & 
                                    (solkat['FLAECHE_total'] < solkat_area_per_EGID_range[1])]
                solkat.drop(columns='FLAECHE_total', inplace=True)

            solkat = solkat.loc[solkat['BFS_NUMMER'].isin(self.sett.bfs_numbers)]
            solkat = copy.deepcopy(solkat)


            # SOLKAT MONTH -------
            # solkat_month = pd.read_parquet(f'{self.sett.calib_scen_preprep_path}/solkat_month_pq.parquet')

            solkat_month['DF_UID'] = solkat_month['DF_UID'].fillna('').astype(str)


            # PV -------
            # pv = pd.read_parquet(f'{self.sett.calib_scen_preprep_path}/pv_pq.parquet')
            pv['xtf_id'] = pv['xtf_id'].fillna('NA').astype(str)
            pv['TotalPower'] = pv['TotalPower'].fillna(0).astype(float)
            
            # date filter by GWR year range + extra PVINST year range
            pv['BeginningOfOperation'] = pd.to_datetime(pv['BeginningOfOperation'], format='%Y-%m-%d', errors='coerce')
            gbauj_range = [pd.to_datetime(f'{self.sett.GWRspec_GBAUJ_minmax[0]}-01-01'), 
                           pd.to_datetime(f'{self.sett.GWRspec_GBAUJ_minmax[1]}-12-31')]
            pv = pv.loc[(pv['BeginningOfOperation'] >= gbauj_range[0]) & (pv['BeginningOfOperation'] <= gbauj_range[1])]
            
            pvinst_date_range = [pd.to_datetime(f'{self.sett.pvinst_pvtrif_elecpri_range_minmax[0]}-01-01'),
                            pd.to_datetime(f'{self.sett.pvinst_pvtrif_elecpri_range_minmax[1]}-12-31')]
            pv = pv.loc[(pv['BeginningOfOperation'] >= pvinst_date_range[0]) & (pv['BeginningOfOperation'] <= pvinst_date_range[1])]
            pv['BeginningOfOperation'] = pv['BeginningOfOperation'].dt.strftime('%Y-%m-%d')

            # filter by PVINST peak capacity
            pv = pv.loc[(pv['TotalPower'] >= self.sett.pvinst_capacity_minmax[0]) & (pv['TotalPower'] <= self.sett.pvinst_capacity_minmax[1])]

            pv = pv.loc[pv["BFS_NUMMER"].isin(self.sett.bfs_numbers)]
            pv = pv.copy()
          
            
            # METEO -------
            # meteo = pd.read_parquet(f'{self.sett.calib_scen_preprep_path}/meteo.parquet')
            
            meteo_col_dir_radiation =  self.sett.WEAspec_meteo_col_dir_radiation
            meteo_col_diff_radiation = self.sett.WEAspec_meteo_col_diff_radiation
            meteo_col_temperature =    self.sett.WEAspec_meteo_col_temperature
            weater_year =              self.sett.WEAspec_weather_year

            meteo_cols = ['timestamp', meteo_col_dir_radiation, meteo_col_diff_radiation, meteo_col_temperature]
            meteo = meteo.loc[:,meteo_cols]

            # get radiation
            meteo['rad_direct'] = meteo[meteo_col_dir_radiation]
            meteo['rad_diffuse'] = meteo[meteo_col_diff_radiation]
            meteo.drop(columns=[meteo_col_dir_radiation, meteo_col_diff_radiation], inplace=True)

            # get temperature
            meteo['temperature'] = meteo[meteo_col_temperature]
            meteo.drop(columns=meteo_col_temperature, inplace=True)

            start_wy, end_wy = pd.to_datetime(f'{weater_year}-01-01 00:00:00'), pd.to_datetime(f'{weater_year}-12-31 23:00:00')
            meteo = meteo.loc[(meteo['timestamp'] >= start_wy) & (meteo['timestamp'] <= end_wy)]

            meteo['t']= meteo['timestamp'].apply(lambda x: f't_{(x.dayofyear -1) * 24 + x.hour +1}')
            meteo_ts = pl.from_pandas(meteo.copy())


            
            # REST -------
            year_rng = [str(yr) for yr in range(self.sett.pvinst_pvtrif_elecpri_range_minmax[0], self.sett.pvinst_pvtrif_elecpri_range_minmax[1]+1)]
            pvtarif_year_range_list = [str(yr_str) for yr_str in year_rng]    
            elecpri_year_range_list = [int(yr_str) for yr_str in year_rng]


            Map_egid_pv = Map_egid_pv.with_columns([pl.col('xtf_id').cast(pl.Utf8)])
          
            Map_gm_ewr = Map_gm_ewr.with_columns([pl.col('bfs').fill_null(0)])
            Map_gm_ewr = Map_gm_ewr.with_columns([pl.col('bfs').cast(pl.Int64).cast(pl.Utf8)])


            # transform 2 digit to 4 digit year
            pvtarif = pvtarif.with_columns([
                    pl.col('year').cast(pl.Int32).alias('year_int'),
                    pl.lit('19').alias('year_prefix'),  # default 1900s                
                 ])
            pvtarif = pvtarif.with_columns([
                pl.when((pl.col('year_int') < 50) | (pl.col('year_int') >= 0)).then(pl.lit('20')).otherwise(pl.lit('19')).alias('year_prefix')
            ])
            pvtarif = pvtarif.with_columns([
                (pl.col('year_prefix') + pl.col('year')).alias('year')
                ])
            pvtarif = pvtarif.filter(pl.col('year').is_in(pvtarif_year_range_list))

            pvtarif = pvtarif.join(Map_gm_ewr, left_on='nrElcom', right_on='nrElcom', how='inner', suffix='_map_gmewr')
            pvtarif = pvtarif.with_columns([pl.col(self.sett.TECspec_pvtarif_col).replace('', 0).cast(pl.Float64)])

            empty_cols = [col for col in pvtarif.columns if pvtarif[col].is_null().all()]
            pvtarif = pvtarif.select([col for col in pvtarif.columns if col not in empty_cols])
            select_cols = ['nrElcom', 'nomEw', 'year', 'bfs', 'idofs'] + self.sett.TECspec_pvtarif_col
            pvtarif = pvtarif.select(select_cols).clone()
            pvtarif = pvtarif.rename({self.sett.TECspec_pvtarif_col[0]: 'pvtarif_Rp_kWh'})
            pvtarif = pvtarif.select(['nrElcom', 'nomEw', 'year', 'bfs', 'pvtarif_Rp_kWh']).clone()

            # elecpri = pl.read_parquet(f'{self.sett.calib_scen_preprep_path}/elecpri.parquet')
            elecpri = elecpri.filter( ( pl.col('category')== self.sett.TECspec_elecpri_category) &
                                      ( pl.col('year').is_in(elecpri_year_range_list)) )  
                                    #   ( pl.col('year') == self.sett.TECspec_elecpri_year) )
            elecpri = elecpri.with_columns([
                (pl.col('energy') + pl.col('grid') + pl.col('aidfee') + pl.col('taxes') ).alias('elecpri_Rp_kWh'), 
                pl.col('year').cast(pl.Utf8),
            ])
            # elecpri = elecpri.select(['bfs_number', 'year', 'elecpri_Rp_kWh']).clone()
            elecpri = elecpri.filter(pl.col('year') == str(self.sett.elecpri_pvtarif_year)).select(['bfs_number', 'year', 'elecpri_Rp_kWh']).clone()


                       
            # build topo_df --------------------------------
            gwr_pl      = pl.from_pandas(gwr.drop(columns=self.sett.topo_df_excl_gwr_cols))
            solkat_pl   = pl.from_pandas(solkat.drop(columns=self.sett.topo_df_excl_solkat_cols))
            pv_pl       = pl.from_pandas(pv.drop(columns=self.sett.topo_df_excl_pv_cols))
            Map_egid_pv = Map_egid_pv.filter(pl.col('xtf_id').is_in(pv_pl['xtf_id'].implode()))


            topo_df_join0 = gwr_pl.filter(
                pl.col('EGID').is_in(Map_egid_pv.select('EGID').to_series().implode())
            )
            topo_df_join1 = topo_df_join0.join(solkat_pl, left_on='EGID', right_on='EGID', how='left', suffix='_solkat')
            topo_df_join2 = topo_df_join1.join(Map_egid_pv, left_on='EGID', right_on='EGID', how='left', suffix='_map_egidpv')
            topo_df_join3 = topo_df_join2.join(pv_pl, left_on='xtf_id', right_on='xtf_id', how='left', suffix='_pv')
            topo_df_join4 = topo_df_join3.join(elecpri, left_on='BFS_NUMMER', right_on='bfs_number', how='left', suffix='_elecpri')
            topo_df_join5 = topo_df_join4.join(pvtarif, left_on=['BFS_NUMMER', 'year'],  right_on=['bfs', 'year'], how='left', suffix='_pvtarif')

            topo_df = topo_df_join5.clone()
            del topo_df_join0, topo_df_join1, topo_df_join2, topo_df_join3, topo_df_join4, topo_df_join5


        # add direction classification =====================================
        if True:
            topo_df_complete = topo_df.filter(pl.col('DF_UID').is_not_null())
            topo_dir = topo_df_complete.with_columns([
                pl.when((pl.col("AUSRICHTUNG") > 135) | (pl.col("AUSRICHTUNG") <= -135))
                .then(pl.lit("north_max_flaeche"))
                .when((pl.col("AUSRICHTUNG") > -135) & (pl.col("AUSRICHTUNG") <= -45))
                .then(pl.lit("east_max_flaeche"))
                .when((pl.col("AUSRICHTUNG") > -45) & (pl.col("AUSRICHTUNG") <= 45))
                .then(pl.lit("south_max_flaeche"))
                .when((pl.col("AUSRICHTUNG") > 45) & (pl.col("AUSRICHTUNG") <= 135))
                .then(pl.lit("west_max_flaeche"))
                .otherwise(pl.lit("Unkown"))
                .alias("Direction_max"), 
                pl.when((pl.col("AUSRICHTUNG") > 135) | (pl.col("AUSRICHTUNG") <= -135))
                .then(pl.lit("north_sum_flaeche"))
                .when((pl.col("AUSRICHTUNG") > -135) & (pl.col("AUSRICHTUNG") <= -45))
                .then(pl.lit("east_sum_flaeche"))
                .when((pl.col("AUSRICHTUNG") > -45) & (pl.col("AUSRICHTUNG") <= 45))
                .then(pl.lit("south_sum_flaeche"))
                .when((pl.col("AUSRICHTUNG") > 45) & (pl.col("AUSRICHTUNG") <= 135))
                .then(pl.lit("west_sum_flaeche"))
                .otherwise(pl.lit("Unkown"))
                .alias("Direction_sum")
                ])
            
            topo_dir = topo_dir.with_columns([
                pl.col("Direction_max").fill_null(0).alias("Direction_max"),
                pl.col("Direction_sum").fill_null(0).alias("Direction_sum")
                ])
            topo_dir = topo_dir.sort(['Direction_max', 'Direction_sum'])

            topo_pivot_max = (
                topo_dir
                .group_by(['EGID', 'Direction_max'])
                .agg(
                    pl.col('FLAECHE').max().alias('max_flaeche'), 
                    )
                .pivot(
                    values=["max_flaeche",],  
                    on='Direction_max')
                    .sort('EGID')
                )
            topo_pivot_sum = (
                topo_dir
                .group_by(['EGID', 'Direction_sum'])
                .agg(
                    pl.col('FLAECHE').sum().alias('sum_flaeche'), 
                    )
                .pivot(
                    values=["sum_flaeche",],  
                    on='Direction_sum')
                    .sort('EGID')
                )
            topo_pivot = topo_pivot_max.join(topo_pivot_sum, on='EGID', how='left', )
            topo_pivot = topo_pivot[['EGID', 'south_max_flaeche', 'west_max_flaeche', 'east_max_flaeche', 'north_max_flaeche', 'south_sum_flaeche', 'west_sum_flaeche', 'east_sum_flaeche', 'north_sum_flaeche',]]

            
            topo_rest = (
                topo_dir
                .group_by(['EGID', 'year'])
                .agg(
                    pl.col('BFS_NUMMER').first().alias('BFS_NUMMER'),
                    pl.col('xtf_id').first().alias('xtf_id'),
                    pl.col('DF_UID').count().alias('n_DF_UID'), 
                    pl.col('GAREA').first().alias('GAREA'),
                    pl.col('GBAUJ').first().alias('GBAUJ'),
                    pl.col('GKLAS').first().alias('GKLAS'),
                    pl.col('GSTAT').first().alias('GSTAT'),
                    pl.col('GWAERZH1').first().alias('GWAERZH1'),
                    pl.col('GENH1').first().alias('GENH1'),
                    # pl.col('GWAERZH2').first().alias('GWAERZH2'),
                    # pl.col('GENH2').first().alias('GENH2'),
                    
                    pl.col('InitialPower').first().alias('InitialPower'),
                    pl.col('TotalPower').first().alias('TotalPower'), 
                    pl.col('elecpri_Rp_kWh').first().alias('elecpri_Rp_kWh'),
                    pl.col('pvtarif_Rp_kWh').first().alias('pvtarif_Rp_kWh'),

                    pl.col('FLAECHE').sum().alias('FLAECHE_total'),
                    )
                )
            topo_agg = topo_rest.join(topo_pivot, on='EGID', how='left', )

            for direction in [
                'north_max_flaeche',
                'east_max_flaeche',
                'south_max_flaeche',
                'west_max_flaeche',
                'north_sum_flaeche',
                'east_sum_flaeche',
                'south_sum_flaeche',
                'west_sum_flaeche',
                ]:
                if direction not in topo_agg.columns:
                    topo_agg = topo_agg.with_columns([
                    pl.lit(0).alias(direction)
                    ])
                else:
                    topo_agg = topo_agg.with_columns([
                        pl.col(direction).fill_null(0).alias(direction)
                        ])


        # export =====================================
        df_approach2 = topo_agg.clone()
        df_approach2.write_parquet( f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_df_approach2.parquet')
        df_approach2.write_csv(     f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_df_approach2.csv')

        # export gdf
        pv_gdf = gpd.read_file(f'{self.sett.calib_scen_preprep_path}/0_{self.sett.name_dir_export}_pv_gdf.geojson')
        df_approach2_pd = df_approach2.to_pandas()
        df_approach2_gdf = df_approach2_pd.merge(pv_gdf[['xtf_id', 'geometry']], how='left', on='xtf_id')
        df_approach2_gdf = gpd.GeoDataFrame(df_approach2_gdf, geometry='geometry', crs=pv_gdf.crs)
        df_approach2_gdf.to_file(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_df_approach2_gdf.geojson', driver='GeoJSON')




    def random_forest_regression(self,):
        print(' * Starting random forest regression approach 2 * ')
        rfr_settings = self.sett.reg2_random_forest_reg_settings

        # data prep ====================

        def split_train_test(df_input, subset_type='train', split_ratio=0.7, seed=42):
            train_df, test_df = train_test_split(df_input, train_size=split_ratio, random_state=seed)
            if subset_type == 'train':
                return train_df
            elif subset_type == 'test':
                return test_df
            else:
                raise ValueError("subset_type must be either 'train' or 'test'")


        # data import + transform 
        df = pd.read_csv(f'{self.sett.calib_scen_path}'f'/{self.sett.name_calib_subscen}_df_approach2.csv')

        categorical_cols = ['GBAUJ', 'GKLAS', 'GSTAT', 
                            'GWAERZH1', 'GENH1', 
                            # 'GWAERZH2', 'GENH2'
                            ]
        df[categorical_cols] = df[categorical_cols].astype('str')
        df['GWAERZH1_str'] = np.where(df['GWAERZH1'].isin(['7410', '7411']), 'heatpump', 'no_heatpump')
        # df['GWAERZH2_str'] = np.where(df['GWAERZH2'].isin(['7410', '7411']), 'heatpump', 'no_heatpump')


        # filtering + splitting 
        df_train = split_train_test(df, 'train')
        df_test = split_train_test(df, 'test')  
        df_train.to_csv(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_df_train.csv', index=False)
        df_test.to_csv(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_df_test.csv', index=False)

        # Residential buildings 3+ units
        df_res3plus = df.loc[df['GKLAS'].isin(['1110', '1121', '1122'])]
        if df_res3plus.shape[0] > 0:
            df_train_res3plus = split_train_test(df_res3plus, 'train')
            df_test_res3plus = split_train_test(df_res3plus, 'test')
            df_train_res3plus.to_csv(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_df_train_res3plus.csv', index=False)
            df_test_res3plus.to_csv(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_df_test_res3plus.csv', index=False)

        # Residential buildings 1-2 units
        df_res1to2 = df.loc[df['GKLAS'].isin(['1110', '1121'])]
        if df_res1to2.shape[0] > 0:
            df_train_res1to2 = split_train_test(df_res1to2, 'train')
            df_test_res1to2 = split_train_test(df_res1to2, 'test')
            df_train_res1to2.to_csv(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_df_train_res1to2.csv', index=False)
            df_test_res1to2.to_csv(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_df_test_res1to2.csv', index=False)

        # Subset: Residential 1-2 units + TotalPower < 20
        df_kwpmax20 = df.loc[(df['GKLAS'].isin(['1110', '1121'])) & (df['TotalPower'] < 20)]
        if df_kwpmax20.shape[0] > 0:
            df_train_kwpmax20 = split_train_test(df_kwpmax20, 'train')
            df_test_kwpmax20 = split_train_test(df_kwpmax20, 'test')
            df_train_kwpmax20.to_csv(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_df_train_kwpmax20.csv', index=False)
            df_test_kwpmax20.to_csv(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_df_test_kwpmax20.csv', index=False)

        # only consider buildings with partial pv installation
        def calc_inst_flaeche(row, ):
            for meth in ['max', 'sum']:
                if row['TotalPower'] > 0 and row['FLAECHE_total'] > 0:
                    inst_total_flaeche = row['TotalPower'] * (1/self.sett.TECspec_kWpeak_per_m2) * self.sett.TECspec_share_roof_area_available

                    for direction in ['south', 'west', 'east', 'north']:
                        row[f"{direction}_{meth}_ratio"] = 0

                    for direction in ['south', 'west', 'east', 'north']:
                        fla_col = f"{direction}_{meth}_flaeche"
                        ratio_col = f"{direction}_{meth}_ratio"

                        if row[fla_col] <= 0:
                            continue

                        max_inst_flaeche = (
                            row[fla_col] * self.sett.TECspec_share_roof_area_available
                        )

                        if inst_total_flaeche <= 0:
                            break

                        if inst_total_flaeche <= max_inst_flaeche:
                            row[ratio_col] = inst_total_flaeche / max_inst_flaeche
                            inst_total_flaeche = 0
                        else:
                            row[ratio_col] = 1
                            inst_total_flaeche -= max_inst_flaeche
                else:
                    for direction in ['south', 'west', 'east', 'north']:
                        row[f"{direction}_{meth}_ratio"] = 0

            return row                    


        df_pvroof_ratio = df.apply(calc_inst_flaeche, axis=1)
        ratio_cols = ['south_max_ratio', 'west_max_ratio', 'east_max_ratio', 'north_max_ratio']
        # ratio_cols = ['south_sum_ratio', 'west_sum_ratio', 'east_sum_ratio', 'north_sum_ratio']
        

        pvroof_ratio20to70_mask =  ((df_pvroof_ratio[ratio_cols] > 0.2) &     
                                    (df_pvroof_ratio[ratio_cols] < 0.7)).any(axis=1)
        df_pvroof_ratio20to70 = df_pvroof_ratio.loc[pvroof_ratio20to70_mask].copy()
        print(f'shape df_pvroof_ratio20to70: {df_pvroof_ratio20to70.shape}')
        if df_pvroof_ratio20to70.shape[0] > 0:
            df_train_pvroof20to70 = split_train_test(df_pvroof_ratio20to70, 'train')
            df_test_pvroof20to70 = split_train_test(df_pvroof_ratio20to70, 'test')
            df_train_pvroof20to70.to_csv(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_df_train_pvroof20to70.csv', index=False)
            df_test_pvroof20to70.to_csv(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_df_test_pvroof20to70.csv', index=False)
            
        pvroof_ratio20to80_mask =  ((df_pvroof_ratio[ratio_cols] > 0.2) &     
                                    (df_pvroof_ratio[ratio_cols] < 0.8)).any(axis=1)
        df_pvroof_ratio20to80 = df_pvroof_ratio.loc[pvroof_ratio20to80_mask].copy()
        print(f'shape df_pvroof_ratio20to80: {df_pvroof_ratio20to80.shape}')
        if df_pvroof_ratio20to80.shape[0] > 0:
            df_train_pvroof20to80 = split_train_test(df_pvroof_ratio20to80, 'train')
            df_test_pvroof20to80 = split_train_test(df_pvroof_ratio20to80, 'test')
            df_train_pvroof20to80.to_csv(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_df_train_pvroof20to80.csv', index=False)
            df_test_pvroof20to80.to_csv(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_df_test_pvroof20to80.csv', index=False)

        pvroof_ratio20to70hard_mask = ((df_pvroof_ratio[ratio_cols] < 0.99) & 
                                       (df_pvroof_ratio[ratio_cols] > 0.2)  &
                                       (df_pvroof_ratio[ratio_cols] < 0.7)).all(axis=1)
        df_pvroof_ratio20to70hard = df_pvroof_ratio.loc[pvroof_ratio20to70hard_mask].copy()
        # not applicable because empty data frame
        print(f'shape df_pvroof_ratio20to70hard: {df_pvroof_ratio20to70hard.shape}')
        if df_pvroof_ratio20to70hard.shape[0] > 0:
            df_train_pvroof20to70hard = split_train_test(df_pvroof_ratio20to70hard, 'train')
            df_test_pvroof20to70hard = split_train_test(df_pvroof_ratio20to70hard, 'test')
            df_train_pvroof20to70hard.to_csv(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_df_train_pvroof20to70hard.csv', index=False)
            df_test_pvroof20to70hard.to_csv(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_df_test_pvroof20to70hard.csv', index=False)
        
        pvroof_ratio20to60_mask =  ((df_pvroof_ratio[ratio_cols] > 0.2) &     
                                    (df_pvroof_ratio[ratio_cols] < 0.6)).any(axis=1)
        df_pvroof_ratio20to60 = df_pvroof_ratio.loc[pvroof_ratio20to60_mask].copy()
        print(f'shape df_pvroof_ratio20to60: {df_pvroof_ratio20to60.shape}')
        if df_pvroof_ratio20to60.shape[0] > 0:
            df_train_pvroof20to60 = split_train_test(df_pvroof_ratio20to60, 'train')
            df_test_pvroof20to60 = split_train_test(df_pvroof_ratio20to60, 'test')
            df_train_pvroof20to60.to_csv(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_df_train_pvroof20to60.csv', index=False)
            df_test_pvroof20to60.to_csv(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_df_test_pvroof20to60.csv', index=False)

        pvroof_ratio20to50_mask =  ((df_pvroof_ratio[ratio_cols] > 0.2) &     
                                    (df_pvroof_ratio[ratio_cols] < 0.5)).any(axis=1)
        df_pvroof_ratio20to50 = df_pvroof_ratio.loc[pvroof_ratio20to50_mask].copy()
        print(f'shape df_pvroof_ratio20to50: {df_pvroof_ratio20to50.shape}')
        if df_pvroof_ratio20to50.shape[0] > 0:
            df_train_pvroof20to50 = split_train_test(df_pvroof_ratio20to50, 'train')
            df_test_pvroof20to50 = split_train_test(df_pvroof_ratio20to50, 'test')
            df_train_pvroof20to50.to_csv(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}df_train_pvroof20to50.csv', index=False)
            df_test_pvroof20to50.to_csv(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}df_test_pvroof20to50.csv', index=False)
                                              


        # random forest regression ====================

        subplot_cols = 3 if len(rfr_settings['reg2_rfrname_dfsuffix_dicts']) >=3 else len(rfr_settings['reg2_rfrname_dfsuffix_dicts'])
        subplot_rows = len(rfr_settings['reg2_rfrname_dfsuffix_dicts']) // subplot_cols + int(len(rfr_settings['reg2_rfrname_dfsuffix_dicts']) % subplot_cols > 0) 
        fig_rfr_subplot = make_subplots(
            rows=subplot_rows,  
            cols=subplot_cols,
            shared_xaxes=True,
            shared_yaxes=True,
            subplot_titles=[
                dict_rfrsett['rfr_mod_name']
                for dict_rfrsett in rfr_settings['reg2_rfrname_dfsuffix_dicts'].values()
            ])        
        fig_bar_rsme = go.Figure()
        

        for i_mod, (mod_key, dict_rfrsett) in enumerate(rfr_settings['reg2_rfrname_dfsuffix_dicts'].items()):

            subplot_row = i_mod // subplot_cols + 1
            subplot_col = i_mod % subplot_cols + 1

            rfr_mod_name = dict_rfrsett['rfr_mod_name']
            df_suffix    = dict_rfrsett['df_suffix']
            kWp_segments = dict_rfrsett['kWp_segments']
            
            segmentation_TF = any([True for kwp in kWp_segments if kwp[0] is not None and kwp[1] is not None])
            y_target_col  = 'TotalPower_segment'    if segmentation_TF else 'TotalPower'

            print(f'   - Running random forest regression for model: {dict_rfrsett["rfr_mod_name"]} df{df_suffix} ')


            # import data & transform 
            df_train_rfr        = pd.read_csv(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_df_train{df_suffix}.csv')
            df_train_rfr_ALL    = pd.read_csv(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_df_train.csv')
            df_test_rfr         = pd.read_csv(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_df_test{df_suffix}.csv')
            df_test_rfr_ALL     = pd.read_csv(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_df_test.csv')

            cols_dtypes_tupls = {
                # 'year': 'int64',
                'BFS_NUMMER': 'category',
                'GAREA': 'float64',
                # 'GBAUJ': 'int64',   
                'GKLAS': 'category',
                # 'GSTAT': 'category',
                'GWAERZH1': 'category',
                'GENH1': 'category',
                'GWAERZH1_str': 'category',
                # 'GWAERZH2': 'category',
                # 'GENH2': 'category',
                # 'GWAERZH2_str': 'category',
                # 'InitialPower': 'float64',
                'TotalPower': 'float64',
                'elecpri_Rp_kWh': 'float64',
                'pvtarif_Rp_kWh': 'float64',
                'FLAECHE_total': 'float64',
                'east_max_flaeche': 'float64',
                'west_max_flaeche': 'float64',
                'north_max_flaeche': 'float64',
                'south_max_flaeche': 'float64',
            }
            df_train_rfr        = df_train_rfr[[col for col in cols_dtypes_tupls.keys() if col in df_train_rfr.columns]].copy()
            df_train_rfr_ALL    = df_train_rfr_ALL[[col for col in cols_dtypes_tupls.keys() if col in df_train_rfr_ALL.columns]].copy()
            df_test_rfr         = df_test_rfr[[col for col in cols_dtypes_tupls.keys() if col in df_test_rfr.columns]].copy()
            df_test_rfr_ALL     = df_test_rfr_ALL[[col for col in cols_dtypes_tupls.keys() if col in df_test_rfr_ALL.columns]].copy()

            df_train_rfr        = df_train_rfr.dropna().copy()
            df_train_rfr_ALL    = df_train_rfr_ALL.dropna().copy()
            df_test_rfr         = df_test_rfr.dropna().copy()
            df_test_rfr_ALL     = df_test_rfr_ALL.dropna().copy()

            for col, dtype in cols_dtypes_tupls.items():
                df_train_rfr[col]     = df_train_rfr[col].astype(dtype)
                df_train_rfr_ALL[col] = df_train_rfr_ALL[col].astype(dtype)
                df_test_rfr[col]      = df_test_rfr[col].astype(dtype)
                df_test_rfr_ALL[col]  = df_test_rfr_ALL[col].astype(dtype)
            
            x_cols = [tupl[0] for tupl in cols_dtypes_tupls.items() if tupl[0] not in [y_target_col, 'TotalPower', ]]


            # partition df into X / y for model
            if segmentation_TF: 
                df_train_rfr[y_target_col] = 'other'
                df_train_rfr_seg = df_train_rfr.copy()

                for i_seg, (min_kWp, max_kWp, _) in enumerate(kWp_segments):
                    # segment_str = f'{min_kWp}to{max_kWp}_kWp_seg' 
                    segment_str = f'seg_{i_seg+1}'
                    mask = (df_train_rfr_seg['TotalPower'] >= min_kWp) & (df_train_rfr_seg['TotalPower'] < max_kWp)
                    df_train_rfr_seg.loc[mask, y_target_col] = segment_str
                
                df_train_rfr_seg[y_target_col] = df_train_rfr_seg[y_target_col].astype('category')
                
                X = df_train_rfr_seg[x_cols].copy()
                y = df_train_rfr_seg[y_target_col].copy()


            elif not segmentation_TF:
                X = df_train_rfr[x_cols].copy()
                y = df_train_rfr[y_target_col].copy()


            # encode categorical variables
            cat_cols = X.select_dtypes(include=["object", "category"]).columns
            encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
            encoded_Arry = encoder.fit_transform(X[cat_cols].astype(str))
            encoded_df = pd.DataFrame(encoded_Arry, columns=encoder.get_feature_names_out(cat_cols))
            X = pd.concat([X.drop(columns=cat_cols).reset_index(drop=True), encoded_df.reset_index(drop=True)], axis=1)


            # rf model -------------------
            if rfr_settings['run_ML_rfr_TF']:

                """
                # # cross validation
                # kf = KFold(n_splits=10, shuffle=True, random_state=42)
                # cv_scores = cross_val_score(rfr_model, X, y, cv=kf, scoring='neg_mean_absolute_error')
                # rfr_model.fit(X, y)

                # # GridSearch Convolution
                # rfr_model = RandomForestRegressor(random_state = dict_rfrsett['random_state'], )
                # param_grid = {
                #     'n_estimators':      dict_rfrsett['n_estimators'],
                #     'min_samples_split': dict_rfrsett['min_samples_split'],
                #     'max_depth':         dict_rfrsett['max_depth'],
                # }
                # grid_search = GridSearchCV(
                #     rfr_model,
                #     param_grid,
                #     # cv=rfr_settings['cross_validation'],
                #     scoring='neg_mean_absolute_error',
                #     n_jobs= dict_rfrsett['n_jobs'],
                #     return_train_score=True,
                # )
                # grid_search.fit(X, y)
                # rfr_model = grid_search.best_estimator_
                """

                # single RandomForest
                if not segmentation_TF:
                    rfr_model = RandomForestRegressor(
                        n_estimators   = dict_rfrsett['n_estimators'],
                        max_depth      = dict_rfrsett['max_depth'],
                        random_state   = dict_rfrsett['random_state'],
                        n_jobs         = dict_rfrsett['n_jobs'],
                    )
                    rfr_model.fit(X, y)

                elif segmentation_TF:
                    rfr_model = RandomForestClassifier(
                        n_estimators   = dict_rfrsett['n_estimators'],
                        max_depth      = dict_rfrsett['max_depth'],
                        random_state   = dict_rfrsett['random_state'],
                        n_jobs         = dict_rfrsett['n_jobs'],
                    )
                    rfr_model.fit(X, y)
                # save model + encoder
                model_name = f'{rfr_mod_name}_model.pkl'
                encoder_name = f'{rfr_mod_name}_encoder.pkl'

                joblib.dump(rfr_model, f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}{model_name}')
                joblib.dump(encoder,   f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}{encoder_name}')

                os.makedirs(f'{self.sett.calib_path}/PVALLOC_calibration_model_coefs', exist_ok=True)
                joblib.dump(rfr_model, f'{self.sett.calib_path}/PVALLOC_calibration_model_coefs/{self.sett.name_calib_subscen}{model_name}')
                joblib.dump(encoder,   f'{self.sett.calib_path}/PVALLOC_calibration_model_coefs/{self.sett.name_calib_subscen}{encoder_name}')



                # save segment distribution
                rfr_segment_dist_dict = {}
                if segmentation_TF:
                    for i_seg, (min_kWp, max_kWp, pick_dist_type) in enumerate(kWp_segments):
                        # segment_str = f'{min_kWp}to{max_kWp}_kWp_seg' 
                        segment_str = f'seg_{i_seg+1}'
                        if pick_dist_type == 'segment_dist':
                            mask = (df_train_rfr_seg['TotalPower'] >= min_kWp) & (df_train_rfr_seg['TotalPower'] < max_kWp)
                            df_segment = df_train_rfr_seg.loc[mask].copy()
                        elif pick_dist_type == 'full_dist':
                            df_segment = df_train_rfr_ALL.copy()
                        elif pick_dist_type is None: 
                            df_segment = df_train_rfr_ALL.copy()


                        rfr_segment_dist_dict[segment_str] = {
                            'dist_type':             pick_dist_type,
                            'nEGID_in_segment':      df_segment.shape[0],
                            'TotalPower_mean_seg' :  df_segment['TotalPower'].mean()                 if df_segment.shape[0] > 0 else 0.0,
                            'TotalPower_std_seg'  :  df_segment['TotalPower'].std()                  if df_segment.shape[0] > 1 else 0.0,
                            'TotalPower_skew_seg':   skew(df_segment['TotalPower'], bias=False)      if df_segment.shape[0] > 3 else 0.0,
                            'TotalPower_kurt_seg':   kurtosis(df_segment['TotalPower'], bias=False)  if df_segment.shape[0] > 1 else 0.0,
                        }

                    # export distributions
                    with open(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}{rfr_mod_name}_kWp_segments.json', 'w') as fp:
                        json.dump(rfr_segment_dist_dict, fp, indent=4)


            # prediction -------------------
            if rfr_settings['run_ML_rfr_TF']:

                # X_test = df_test_rfr.drop(columns=['TotalPower', ])
                X_test = df_test_rfr[x_cols].copy()
                encoded_test_array = encoder.transform(X_test[cat_cols].astype(str))
                encoded_test_df = pd.DataFrame(encoded_test_array, columns=encoder.get_feature_names_out(cat_cols))
                X_test_final = pd.concat([X_test.drop(columns=cat_cols).reset_index(drop=True), encoded_test_df.reset_index(drop=True)], axis=1)
                X_test_final = X_test_final[X.columns]


                X_test_ALL = df_test_rfr_ALL[x_cols].copy()
                encoded_testALL_array = encoder.transform(X_test_ALL[cat_cols].astype(str))
                encoded_testALL_df = pd.DataFrame(encoded_testALL_array, columns=encoder.get_feature_names_out(cat_cols))
                X_test_ALL_final = pd.concat([X_test_ALL.drop(columns=cat_cols).reset_index(drop=True), encoded_testALL_df.reset_index(drop=True)], axis=1)
                X_test_ALL_final = X_test_ALL_final[X.columns]

                if not segmentation_TF:
                    # pred values
                    test_preds = rfr_model.predict(X_test_final)
                    df_test_rfr[f'pred{rfr_mod_name}'] = test_preds

                    test_pred_ALL = rfr_model.predict(X_test_ALL_final)
                    df_test_rfr_ALL[f'pred{rfr_mod_name}'] = test_pred_ALL

                elif segmentation_TF:
                    # pred segments
                    test_preds = rfr_model.predict(X_test_final)
                    # df_test_rfr[y_target_col]                   = test_preds
                    df_test_rfr[f'pred{rfr_mod_name}_segments'] = test_preds

                    test_pred_ALL = rfr_model.predict(X_test_ALL_final)
                    df_test_rfr_ALL[f'pred{rfr_mod_name}_segments'] = test_pred_ALL


                    # pred values
                    # idx = 1
                    # segment_str, segment_dict = list(rfr_segment_dist_dict.keys())[idx], rfr_segment_dist_dict[list(rfr_segment_dist_dict.keys())[idx]]

                    df_test_rfr[f'pred{rfr_mod_name}'] = np.nan
                    df_test_rfr_ALL[f'pred{rfr_mod_name}'] = np.nan

                    for segment_str, segment_dict in rfr_segment_dist_dict.items():
                        mask = df_test_rfr[f'pred{rfr_mod_name}_segments'] == segment_str
                        n_rows = mask.sum()
                        if n_rows == 0:
                            continue                        

                        nEGID     = segment_dict['nEGID_in_segment']
                        mean      = segment_dict['TotalPower_mean_seg']
                        skewness  = segment_dict['TotalPower_skew_seg']
                        kurto     = segment_dict['TotalPower_kurt_seg']
                        if 'stedev_factor' in list(dict_rfrsett.keys()):
                            stdev = segment_dict['TotalPower_std_seg'] * dict_rfrsett['stdev_factor']
                        else:
                            stdev     = segment_dict['TotalPower_std_seg'] 

                        if stdev == 0:
                            df_test_rfr.loc[mask, f'pred{rfr_mod_name}'] = mean
                            continue

                        dist_seg = pearson3.rvs(skew=skewness, loc=mean, scale=stdev, size=n_rows)
                        df_test_rfr.loc[mask, f'pred{rfr_mod_name}'] = dist_seg
                        df_test_rfr.loc[mask, f'pred{rfr_mod_name}'] = np.clip(dist_seg, min_kWp, max_kWp)


                        mask_ALL = df_test_rfr_ALL[f'pred{rfr_mod_name}_segments'] == segment_str
                        n_rows_ALL = mask_ALL.sum()
                        if n_rows_ALL == 0:
                            continue
                            
                        nEGID_ALL     = segment_dict['nEGID_in_segment']
                        mean_ALL      = segment_dict['TotalPower_mean_seg']
                        skewness_ALL  = segment_dict['TotalPower_skew_seg']
                        kurto_ALL     = segment_dict['TotalPower_kurt_seg']
                        if 'stedev_factor' in list(dict_rfrsett.keys()):
                            stdev_ALL = segment_dict['TotalPower_std_seg'] * dict_rfrsett['stdev_factor']
                        else:
                            stdev_ALL     = segment_dict['TotalPower_std_seg']

                        if stdev_ALL == 0:
                            df_test_rfr_ALL.loc[mask_ALL, f'pred{rfr_mod_name}'] = mean_ALL
                            continue
                        dist_seg_ALL = pearson3.rvs(skew=skewness_ALL, loc=mean_ALL, scale=stdev_ALL, size=n_rows_ALL)
                        df_test_rfr_ALL.loc[mask_ALL, f'pred{rfr_mod_name}'] = dist_seg_ALL
                   

            # export test dfs with prediction -------------------
            df_test_rfr.to_csv(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_df_test{df_suffix}.csv')




            # visualization ====================
            if (rfr_settings['run_ML_rfr_TF'] & rfr_settings['visualize_ML_rfr_TF']):

                # RFR prediction plot -------------------
                fig = go.Figure()

                for i_seg, (min_kWp, max_kWp, _) in enumerate(kWp_segments):
                    segmentation_TF = any([True for kwp in kWp_segments if kwp[0] is not None and kwp[1] is not None])
                    color_idx = i_seg % len(px.colors.qualitative.Plotly)
                    color_seg = px.colors.qualitative.Plotly[color_idx]

                    if not segmentation_TF:
                        min_kWp = df_test_rfr['TotalPower'].min()
                        max_kWp = df_test_rfr['TotalPower'].max()

                    # segment_str = f'{min_kWp:.1f}to{max_kWp:.1f}_kWp_seg' 
                    segment_str = f'seg_{i_seg+1}'
                    if not segmentation_TF: 
                        df_plot_seg = df_test_rfr.copy()
                        df_plot_seg_ALL = df_test_rfr_ALL.copy()
                    elif segmentation_TF:
                        df_plot_seg = df_test_rfr.loc[df_test_rfr[f'pred{rfr_mod_name}_segments'] == segment_str].copy()
                        # df_plot_seg = df_test_rfr.loc[(df_test_rfr['TotalPower'] >= min_kWp) & (df_test_rfr['TotalPower'] < max_kWp)].copy()
                        df_plot_seg_ALL = df_test_rfr_ALL.loc[df_test_rfr_ALL[f'pred{rfr_mod_name}_segments'] == segment_str].copy()


                    # scatter
                    def add_scatter_trace(fig_plot, df_plot, rfr_mod_name, color_seg, segment_str, 
                                          psize=3, legend_suffix = '', row=None, col=None): 
                        trace = go.Scatter(
                            y=df_plot['TotalPower'],
                            x=df_plot[f'pred{rfr_mod_name}'],
                            mode='markers',
                            name=f'{rfr_mod_name}-{segment_str}({min_kWp:.1f}to{max_kWp:.1f}) scatter{legend_suffix}',
                            marker=dict(size=psize, opacity=0.4),
                            marker_color=color_seg,
                        )
                        
                        # return fig_plot
                        if row is not None and col is not None:
                            fig_plot.add_trace(trace, row=row, col=col)
                        else:
                            fig_plot.add_trace(trace)
                        return fig_plot
                    
                    add_scatter_trace(fig,             df_plot_seg_ALL, rfr_mod_name, 'gray', segment_str, legend_suffix = ' - all')
                    add_scatter_trace(fig,             df_plot_seg, rfr_mod_name, color_seg, segment_str)
                    add_scatter_trace(fig_rfr_subplot, df_plot_seg, rfr_mod_name, color_seg, segment_str, row=subplot_row, col=subplot_col)


                    # diagonale
                    max_diag_val =  max_kWp  if i_seg < len(kWp_segments)-1 else  df_plot_seg['TotalPower'].max()
                    min_diag_val =  min_kWp     #  df_plot_seg['TotalPower'].min()
                    
                    def add_diag_trace(fig_plot, max_diag_val, min_diag_val, color_seg, segment_str, row=None, col=None):
                        trace = go.Scatter(
                            x=[min_diag_val*1.0, max_diag_val*1.0],
                            y=[min_diag_val*1.0, max_diag_val*1.0],
                            mode='lines',
                            name=f'{rfr_mod_name}-{segment_str} diag',
                            line=dict(dash='dash'),
                            line_color=color_seg,
                        )
                        if row is not None and col is not None:
                            fig_plot.add_trace(trace, row=row, col=col)
                        else:
                            fig_plot.add_trace(trace)
                        return fig_plot
                    add_diag_trace(fig,             max_diag_val, min_diag_val, color_seg, segment_str)
                    add_diag_trace(fig_rfr_subplot, max_diag_val, min_diag_val, color_seg, segment_str, row=subplot_row, col=subplot_col)


                    # distribution
                    if segmentation_TF: 
                        segment_dict = rfr_segment_dist_dict[segment_str]
                        nEGID     = segment_dict['nEGID_in_segment']
                        mean      = segment_dict['TotalPower_mean_seg']
                        stdev     = segment_dict['TotalPower_std_seg']
                        skewness  = segment_dict['TotalPower_skew_seg']
                        kurto     = segment_dict['TotalPower_kurt_seg']

                        if stdev > 0:
                            if i_seg < len(kWp_segments)-1:
                                min_linspace, max_linspace = min_kWp, max_kWp
                            elif i_seg == len(kWp_segments) -1:
                                min_linspace, max_linspace = min_kWp, df_plot_seg['TotalPower'].max()

                            dist_linspace = np.linspace(min_linspace*0.8, max_linspace*1.2 , 200)
                            dist_pdf = pearson3.pdf(dist_linspace, skew=skewness, loc=mean, scale=stdev)
                            dist_pdf_scaled = dist_pdf # * dist_pdf.max()

                            # grouping dist legends by axis for nicer plot handling
                            x_legend_added = True if i_seg == len(kWp_segments)-1 else False
                            y_legend_added = True if i_seg == len(kWp_segments)-1 else False
                            x_group = f'{rfr_mod_name}_dist_x'
                            y_group = f'{rfr_mod_name}_dist_y'

                            # ...existing code...
                            # inside the segmentation_TF and stdev > 0 block, replace the two fig.add_trace(...) with:
                            dist_name_x = 'Distributions (x-axis)'
                            dist_name_y = 'Distributions (y-axis)'

                            fig.add_trace(
                                go.Scatter(
                                    y=dist_pdf_scaled,
                                    x=dist_linspace,
                                    mode='lines',
                                    # name=f'{rfr_mod_name}-{segment_str} dist1 (train kWp)',
                                    name=dist_name_x,
                                    legendgroup=x_group,
                                    showlegend= x_legend_added,
                                    line_color = color_seg,
                                )
                            )
                            fig.add_trace(
                                go.Scatter(
                                    x=dist_pdf_scaled,
                                    y=dist_linspace,
                                    mode='lines',
                                    # name=f'{rfr_mod_name}-{segment_str} dist2 (train kWp)',
                                    name=dist_name_y,
                                    legendgroup=y_group,
                                    showlegend= y_legend_added,
                                    line_color = color_seg,
                                )
                            )


                fig.update_layout(
                    title=f'Random Forest: {rfr_mod_name}, df: {df_suffix} (Pred vs Actual)',
                    xaxis_title=f'Pred Pwr {df_test_rfr.shape[0]} nEGIDs',
                    yaxis_title='Total Power (kWp)',
                    legend_title=f'{rfr_mod_name} - Segments',
                    template='plotly_white',
                )

                # export
                fig.write_html(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}{rfr_mod_name}_rfr_kWp_actualVSpred.html')

                # RMSE bar plot -------------------
                if (df_test_rfr['TotalPower'].isna().sum() > 0) | (df_test_rfr[f'pred{rfr_mod_name}'].isna().sum() > 0):
                    df_test_rfr.loc[df_test_rfr[f'pred{rfr_mod_name}'].isna()]

                    if (df_test_rfr['TotalPower'].isna().sum() == df_test_rfr.shape[0]) | (df_test_rfr[f'pred{rfr_mod_name}'].isna().sum() == df_test_rfr.shape[0]) :
                        print(f' - All TotalPower values are NaN, skipping RMSE calculation for {rfr_mod_name}.')
                    else:
                        df_test_rfr = df_test_rfr.dropna(subset=['TotalPower', f'pred{rfr_mod_name}'])

                df_test_rfr[f'pred{rfr_mod_name}'].isna().sum()
                rmse = root_mean_squared_error(df_test_rfr['TotalPower'], df_test_rfr[f'pred{rfr_mod_name}'])

                fig_bar_rsme.add_trace(
                    go.Bar(
                        x=[rfr_mod_name],
                        y=[rmse],
                        name=f'RMSE {rfr_mod_name}',
                        text=[f'{rmse:.2f} kWp'],
                        textposition='auto',
                    )
                )


        # export rsme barplot
        fig_bar_rsme.update_layout(
            title='Random Forest Regression - RMSE Comparison',
            xaxis_title='RFR Model',
            yaxis_title='RMSE (kWp)',
            template='plotly_white',
        )
        fig_bar_rsme.write_html(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_rfr_kWp_RMSE_comparison.html')

        # export makesubplot
        fig_rfr_subplot.update_layout(
            title='Random Forest (Prediction of Segment Distribution) - Subplots',
            xaxis_title='Predicted Power (kWp)',
            yaxis_title='Actual Total Power (kWp)',
            template='plotly_white'
        )
        fig_rfr_subplot.write_html(f'{self.sett.calib_scen_path}/{self.sett.name_calib_subscen}_rfr_kWp_actualVSpred_subplots.html')

    print(' * Finished random forest regression approach 2 * ')





if __name__ == '__main__':

    # preprep calibration --------------------------------
    preprep_list = [
    #     # Calibration_Settings(), 

        Calibration_Settings(
            # name_dir_export='calib_mini_debug',
            # name_preprep_subsen='bfs1201',
            # name_dir_export='calib_all_CH_bfs3',
 
            name_dir_export='calib_all_CH_bfs_TEST',
            name_calib_subscen='reg2_all_CH_bfs',
            bfs_numbers=[
                4203, 4204, 4726, 4761, 5391, 
                ],
            n_rows_import                     = None,
            rerun_import_and_preprp_data_TF   = True,
            export_gwr_ALL_building_gdf_TF    = False, 

            run_concatenate_preprep_data_TF         = True,
            run_approach1_fit_optim_costfunction_TF = True, 
            run_approach2_regression_instsize_TF    = True,
            run_appr2_random_forest_reg_TF          = True,
            reg2_random_forest_reg_settings         = {
                'run_ML_rfr_TF': True,
                'visualize_ML_rfr_TF': True,
                'reg2_rfrname_dfsuffix_dicts': {

                    'mod1a': {
                        'rfr_mod_name': '_rfr1a', 
                        'df_suffix': '',

                        'random_state':         None,    # default: None  # | None,    
                        'n_jobs':               -1,      # default: None  # | -1,  
                        'cross_validation':     None, 
                        'n_estimators':         600  ,    # default: 100   # | 1,       
                        'min_samples_split':    2    ,    # default: 2     # | 1000,    
                        'max_depth':            40   ,    # default: None  # | 3,       
                        'kWp_segments': [(None, None, 'full_dist')],
                        }, 
                    'mod2b': {
                        'rfr_mod_name': '_rfr2b', 
                        'df_suffix': '_pvroof20to70',

                        'random_state':         None,    # default: None  # | None,    
                        'n_jobs':               -1,      # default: None  # | -1,  
                        'cross_validation':     None, 
                        'n_estimators':         600  ,    # default: 100   # | 1,       
                        'min_samples_split':    2     ,    # default: 2     # | 1000,    
                        'max_depth':            40   ,    # default: None  # | 3,
                        'kWp_segments': [(None, None, 'full_dist')],
                       }, 
                },},

        ), 
    ]

    for i_prep, prep_sett in enumerate(preprep_list):
        print('')
        preprep_class = Calibration(prep_sett)
        # preprep_class.import_and_preprep_data() if preprep_class.sett.rerun_import_and_preprp_data_TF else None

    calib_class = Calibration(preprep_list[0])
    # calib_class.concatenate_prerep_data()           if calib_class.sett.run_concatenate_preprep_data_TF else None
    calib_class.approach2_regression_instsize()     if calib_class.sett.run_approach2_regression_instsize_TF else None
    calib_class.random_forest_regression()          if calib_class.sett.run_appr2_random_forest_reg_TF else None

    # calib_class.approach1_fit_optim_cost_function()     if calib_class.sett.run_approach1_fit_optim_costfunction_TF else None


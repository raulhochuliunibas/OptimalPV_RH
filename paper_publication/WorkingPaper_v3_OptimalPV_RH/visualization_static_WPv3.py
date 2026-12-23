import sys
import os
import fnmatch

# ensure repo root is on sys.path so `src` package can be imported when
# running this script from the paper_publication/EconLunch_Unibas folder
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.visualization_static.visualization_static import static_plotter_class

if __name__ == "__main__":

    plotter = static_plotter_class(
        export_dir_list = ['paper_publication', 'WorkingPaper_v3_OptimalPV_RH', 'figures'],
    )
    plotter.line_opacity    = 0.65
    plotter.plot_width      = 4
    plotter.plot_height     = 5.3
    plotter.plot_dpi        = 300
    plotter.show_plt_TF     = False

    plotter.scen_default_color_map = {
        'pvalloc_LRG4_max_fixpv2023':          (200, 50, 50),      # red (keep)
        # 'pvalloc_26nbfs_LRG_max_1hll':      (200, 140, 40),  # orange (instead of yellow)
        # 'pvalloc_LRG4_max_fixpv2023_As6p0':      (                               
        # A = orange, B = green, C = blue; hoypv2023 variants share the tone of their fixpv2023 counterpart
        'pvalloc_LRG4_max_fixpv2023_As8p0':     (230, 130, 30),  # orange
        'pvalloc_LRG4_max_fixpv2023_Bs0p8':     (60, 160, 90),   # green (less neon)
        'pvalloc_LRG4_max_fixpv2023_Cs6p6':     (40, 90, 190),   # blue
        'pvalloc_LRG4_max_fixpv2023_Cs6p8':     (90, 140, 220),  # light blue
        'pvalloc_LRG4_max_fixpv2023_Cs8p6':     (20, 60, 140),   # dark blue
        'pvalloc_LRG4_max_fixpv2023_Cs8p8':     (60, 170, 210),  # cyan-blue

        'pvalloc_LRG4_max_fixpv2023_gridoptim':    (180, 140, 190),    # lilac

        # MAIN scenarios (strongest, most distinct colours): kev red, As8p0 orange, Bs0p8 green,
        #   Cs8p8 blue, gridoptim lilac, nokev grey. Other A/B/C shades sit lighter or darker around them.
        # PRIME COLORS (for later use) -------------------------------------
        #   BAU / kev   = (200,  50,  50)   red
        #   no subsidy  = ( 70,  70,  70)   dark grey (reference line, must stay visible at line_opacity 0.65)
        #   random      = (150, 150, 150)   mid grey (lighter than no subsidy)
        #   A subsidies = (230, 130,  30)   orange
        #   B subsidies = ( 60, 160,  90)   green
        #   C subsidies = ( 40,  90, 190)   blue
        #   gridoptim   = (180, 140, 190)   lilac
        # Within a subsidy type: one hue, light -> dark with increasing scenario parameter,
        # the prime color sits in the middle of each ramp.
        # ------------------------------------------------------------------
        'pvalloc_LRG7_fixpv2023_max_kev':           (200, 50, 50),      # red (keep)
        'pvalloc_LRG7_preprepMay26_max_kev':        (200, 50, 50),      # red, dashed (see linedash map)
        'pvalloc_LRG7_fixpv2023_max_nokev':         ( 70,  70,  70),    # dark grey
        'pvalloc_LRG7_fixpv2023_rnd':               (150, 150, 150),    # mid grey (lighter than nokev)
        'pvalloc_LRG7_fixpv2023_gridoptim':         (180, 140, 190),    # lilac

        # A = orange ramp
        'pvalloc_LRG7_fixpv2023_max_As4p0':         (250, 205, 140),    # light orange
        'pvalloc_LRG7_fixpv2023_max_As6p0':         (200, 100,  20),    # dark orange
        'pvalloc_LRG7_fixpv2023_max_As8p0':         (240, 165,  40),    # MAIN orange (yellowish)

        # B = green ramp
        'pvalloc_LRG7_fixpv2023_max_Bs0p4':         (150, 215, 165),    # light green
        'pvalloc_LRG7_fixpv2023_max_Bs0p8':         ( 60, 160,  90),    # MAIN green

        # C = blue ramp, ordered by the pY digit first (results cluster by pY: p4 / p6 / p8), then by sX
        'pvalloc_LRG7_fixpv2023_max_Cs4p4':         (190, 215, 245),    # pale blue
        'pvalloc_LRG7_fixpv2023_max_Cs6p4':         (165, 200, 240),
        'pvalloc_LRG7_fixpv2023_max_Cs8p4':         (140, 180, 235),
        'pvalloc_LRG7_fixpv2023_max_Cs4p6':         (115, 160, 225),
        'pvalloc_LRG7_fixpv2023_max_Cs6p6':         ( 90, 135, 215),
        'pvalloc_LRG7_fixpv2023_max_Cs8p6':         ( 65, 110, 200),
        'pvalloc_LRG7_fixpv2023_max_Cs4p8':         (  0, 140, 210),    # azure (kept apart from MAIN blue Cs8p8, they share plots)
        'pvalloc_LRG7_fixpv2023_max_Cs6p8':         ( 20,  45, 120),    # navy
        'pvalloc_LRG7_fixpv2023_max_Cs8p8':         ( 40,  90, 190),    # MAIN blue

        # Robustness variants: same colour family as the fixpv2023 counterpart, but a clearly different shade
        #   so they stay apart even where a wrapper replaces the linedash map.
        #   C variants use a teal ramp because the blue ramp is already full.
        'pvalloc_LRG7_fixpv2025_max_kev':           (230, 125, 115),    # salmon red
        'pvalloc_LRG7_hoypv2023_max_kev':           (130,  25,  35),    # dark red
        'pvalloc_LRG7_hoypv2023_max_nokev':         ( 95, 110, 130),    # slate grey
        'pvalloc_LRG7_hoypv2023_max_As8p0':         (150,  95,  10),    # dark amber
        'pvalloc_LRG7_hoypv2023_max_Bs0p8':         ( 25, 100,  50),    # dark green
        'pvalloc_LRG7_hoypv2023_max_Cs6p6':         (150, 215, 225),    # light teal
        'pvalloc_LRG7_hoypv2023_max_Cs8p6':         ( 70, 180, 200),    # teal
        'pvalloc_LRG7_hoypv2023_max_Cs8p8':         ( 20, 135, 155),    # dark teal
        'pvalloc_LRG7_hoypv2023_max_Cs6p8':         (  0,  85, 105),    # deep teal

        # Weather years: one red ramp, light -> dark with the weather year; BU (weather year 2022) is the prime red inside it.
        #   Checked as an ordinal ramp (dataviz validator: monotone lightness, steps >= 0.06 L apart, light end >= 2:1 on white)
        #   for lines at full opacity -> plot_PVprod_WeatherRobustness_wrapper sets line_opacity = 1.0. Neighbouring steps are
        #   close (dE ~7), so the wrapper adds a marker per year. Close to fixpv2025 (salmon) / hoypv2023 (dark red): don't mix.
        'pvalloc_LRG7_fixpv2023_w2019_max_kev':     (254, 142, 133),    # light salmon
        'pvalloc_LRG7_fixpv2023_w2020_max_kev':     (250,  99,  92),    # coral
        'pvalloc_LRG7_fixpv2023_w2021_max_kev':     (225,  75,  71),    # light red
        'pvalloc_LRG7_fixpv2023_w2023_max_kev':     (163,   1,  21),    # crimson
    }
    plotter.simple_scen_name_mapping = {
        'pvalloc_LRG7_fixpv2023_max_kev':                       'BU', 
        'pvalloc_LRG7_fixpv2023_max_nokev':                     'NOSUB', 
        'pvalloc_LRG7_fixpv2023_max_As4p0':                     'As4',
        'pvalloc_LRG7_fixpv2023_max_As6p0':                     'As6',
        'pvalloc_LRG7_fixpv2023_max_As8p0':                     'As8',
        'pvalloc_LRG7_fixpv2023_max_Bs0p4':                     'Br4',
        'pvalloc_LRG7_fixpv2023_max_Bs0p8':                     'Br8',
        'pvalloc_LRG7_fixpv2023_max_Cs4p4':                     'Cs4r4',  
        'pvalloc_LRG7_fixpv2023_max_Cs6p4':                     'Cs6r4',  
        'pvalloc_LRG7_fixpv2023_max_Cs8p4':                     'Cs8r4',  
        'pvalloc_LRG7_fixpv2023_max_Cs4p6':                     'Cs4r6',  
        'pvalloc_LRG7_fixpv2023_max_Cs6p6':                     'Cs6r6',  
        'pvalloc_LRG7_fixpv2023_max_Cs8p6':                     'Cs8r6',  
        'pvalloc_LRG7_fixpv2023_max_Cs4p8':                     'Cs4r8',  
        'pvalloc_LRG7_fixpv2023_max_Cs6p8':                     'Cs6r8',  
        'pvalloc_LRG7_fixpv2023_max_Cs8p8':                     'Cs8r8',  
        'pvalloc_LRG7_fixpv2023_gridoptim':                     'GO', 
        'pvalloc_LRG7_fixpv2023_rnd':                           'RND',
        'pvalloc_LRG7_fixpv2023_max_kev_histconstr_e40pv6':     'PCH',
        'pvalloc_LRG7_fixpv2025_max_kev':                       'BU-pe2025', 
        'pvalloc_LRG7_hoypv2025_max_kev':                       'BU-HOY-pe2025', 
        'pvalloc_LRG7_hoypv2023_max_kev':                       'BU-HOY',
        'pvalloc_LRG7_hoypv2023_max_As8p0':                     'As8p0-HOY',
        'pvalloc_LRG7_hoypv2023_max_Bs0p8':                     'Bs0p8-HOY',
        'pvalloc_LRG7_hoypv2023_max_Cs4p8':                     'Cs4p8-HOY',
        'pvalloc_LRG7_hoypv2023_max_Cs6p6':                     'Cs6p6-HOY',
        'pvalloc_LRG7_hoypv2023_max_Cs6p8':                     'Cs6p8-HOY',
        'pvalloc_LRG7_hoypv2023_max_Cs8p6':                     'Cs8p6-HOY',
        'pvalloc_LRG7_hoypv2023_max_Cs8p8':                     'Cs8p8-HOY',
        'pvalloc_LRG7_hoypv2023_max_nokev':                     'NOSUB-HOY',
        'pvalloc_LRG7_fixpv2023_w2019_max_kev':                 'BU-W2019',
        'pvalloc_LRG7_fixpv2023_w2020_max_kev':                 'BU-W2020',
        'pvalloc_LRG7_fixpv2023_w2021_max_kev':                 'BU-W2021',
        'pvalloc_LRG7_fixpv2023_w2023_max_kev':                 'BU-W2023',

        'asdf1':     'BU-ALL',
        'asdf12':     'C-ALL',
    }
    # Options for scen_default_linedash_marker_map entries: ('line style', 'marker')
    #
    # Line styles (matplotlib linestyle):
    #   'solid'    or '-'     solid line
    #   'dashed'   or '--'    dashed line
    #   'dashdot'  or '-.'    dash-dot line
    #   'dotted'   or ':'     dotted line
    #   'None' / ' ' / ''     no line (markers only)
    #
    # Markers (matplotlib marker):
    #   'o'  circle            'D'  diamond            'd'  thin diamond
    #   's'  square            'p'  pentagon           '*'  star
    #   'h'  hexagon1          'H'  hexagon2           '8'  octagon
    #   'v'  triangle down     '^'  triangle up        '<'  triangle left     '>'  triangle right
    #   '1'  tri down (lines)  '2'  tri up (lines)     '3'  tri left (lines)  '4'  tri right (lines)
    #   '+'  plus              'P'  plus (filled)      'x'  x                 'X'  x (filled)
    #   '.'  point             ','  pixel              '|'  vertical line     '_'  horizontal line
    #   ''   no marker
    #
    # Note: 't' is not a matplotlib marker (used for 'pvalloc_LRG7_fixpv2023_max_Bs0p8'); pick one from the list above.
    plotter.scen_default_linedash_marker_map = {
        # ma
        'pvalloc_LRG4_max_fixpv2023':         ('solid', 'o'), 
        'pvalloc_LRG7_preprepMay26_max_kev':  ('dashed', ''),

        'pvalloc_LRG7_fixpv2023_max_kev':                    ('solid', ''),
        'pvalloc_LRG7_fixpv2023_max_nokev':                  ('solid', 'o'),
        'pvalloc_LRG7_fixpv2023_max_As4p0':                  ('solid', 'o'),
        'pvalloc_LRG7_fixpv2023_max_As6p0':                  ('solid', 'o'),
        'pvalloc_LRG7_fixpv2023_max_As8p0':                  ('solid', 'o'),
        'pvalloc_LRG7_fixpv2023_max_Bs0p4':                  ('solid', 'o'),
        'pvalloc_LRG7_fixpv2023_max_Bs0p8':                  ('solid', 'o'),
        'pvalloc_LRG7_fixpv2023_max_Cs4p4':                  ('solid', 'o'),
        'pvalloc_LRG7_fixpv2023_max_Cs6p4':                  ('solid', 'o'),
        'pvalloc_LRG7_fixpv2023_max_Cs8p4':                  ('solid', 'o'),
        'pvalloc_LRG7_fixpv2023_max_Cs4p6':                  ('solid', 'o'),
        'pvalloc_LRG7_fixpv2023_max_Cs6p6':                  ('solid', 'o'),
        'pvalloc_LRG7_fixpv2023_max_Cs8p6':                  ('solid', 'o'),
        'pvalloc_LRG7_fixpv2023_max_Cs4p8':                  ('solid', 'o'),
        'pvalloc_LRG7_fixpv2023_max_Cs6p8':                  ('solid', 'o'),
        'pvalloc_LRG7_fixpv2023_max_Cs8p8':                  ('solid', 'o'),
        'pvalloc_LRG7_fixpv2023_gridoptim':                  ('solid', 'o'),
        'pvalloc_LRG7_fixpv2023_rnd':                        ('solid', 'o'),
        'pvalloc_LRG7_fixpv2023_max_kev_histconstr_e40pv6':  ('solid', 'o'),
        'pvalloc_LRG7_fixpv2025_max_kev':                    ('solid', 'o'),
        'pvalloc_LRG7_hoypv2023_max_kev':                    ('solid', 'o'),
        'pvalloc_LRG7_hoypv2023_max_As8p0':                  ('solid', 'o'),
        'pvalloc_LRG7_hoypv2023_max_Bs0p8':                  ('solid', 'o'),
        'pvalloc_LRG7_hoypv2023_max_Cs6p6':                  ('solid', 'o'),
        'pvalloc_LRG7_hoypv2023_max_Cs6p8':                  ('solid', 'o'),
        'pvalloc_LRG7_hoypv2023_max_Cs8p6':                  ('solid', 'o'),
        'pvalloc_LRG7_hoypv2023_max_Cs8p8':                  ('solid', 'o'),
        'pvalloc_LRG7_hoypv2023_max_nokev':                  ('solid', 'o'),
    }


    # ======================================================================
    #%% Graph WRAPPERS
    # ======================================================================

    #%% BU HOY to Aggregated values ==========================================================
    def plot_PVprod_BU_HOYtoAgg_wrapper(plotter , plot_width = None, plot_height = None,
                                        n_iter_range_list_func = None,
                                        show_value_lables = None, 
                                        ):
        
        plotter_BUsing = plotter.copy()
        rgb_red =       (200, 50, 50)      # red (keep)     (200, 50, 50)
        rgb_green =     (60, 180, 60)
        rgb_yellow =    (200, 140, 40)
        rgb_grey =      (150, 150, 150)
        rgb_nokev =     rgb_grey


        # HOY
        for iter in [   
            # 6, 
            7, 8, 
            # 9, 
            ]:
            plotter_BUsing.plot_gridnode_HOY( 
                scen                = 'pvalloc_LRG7_fixpv2023_max_kev' ,
                hours_incl_list     = list(range(4920 + 3*24, 4920 + 5*24)),
                iter                = iter,
                gridnode            = '524',      # '754',
                export_name         = f"02_gridnode_feedin_threshold_HOY_iter{iter}",
                # title               = f"Gridnode XY, Iter: {iter}",
                below_threshold_rgb = rgb_green,
                above_threshold_rgb = rgb_red,
                y_range             = (0, 800), 
            )

        plotter_BUsing.scen_default_linedash_marker_map = {
            'pvalloc_LRG7_fixpv2023_max_kev':     ('solid',  'o'),
            'pvalloc_LRG7_fixpv2023_max_nokev':   ('solid', 'o'),        

        }

        niter_range_BUsing = [ n for n in range(1, 15+1) ]
        # excess feedin
        plotter_BUsing.scen_default_color_map = {
            'pvalloc_LRG7_fixpv2023_max_kev':      rgb_red,   
            'pvalloc_LRG7_fixpv2023_max_nokev':    rgb_nokev
        }
        plotter_BUsing.plot_PVproduction_line(
            csv_file=PVprod_csv_file, 
            scen_incl_list= ['pvalloc_LRG7_fixpv2023_max_kev', 
                                'pvalloc_LRG7_fixpv2023_max_nokev'],
            n_iter_range_list= niter_range_BUsing,
            export_name='03_line_PVproduction_0_Def_excfeedin',
            y_col='feedin_atnode_loss_kW',
            y_scaling= 1e6,
            y_label='Agg. Excess Feed-in (GWh)',
            title='Agg. Exc Feedin - Default',
            # value_label_iters=False,   # None = no point-value tags (see show_value_labels)
        )

        # taken feedin
        plotter_BUsing.scen_default_color_map = {
            'pvalloc_LRG7_fixpv2023_max_kev':      rgb_green,   
            'pvalloc_LRG7_fixpv2023_max_nokev':    rgb_nokev
        }
        plotter_BUsing.plot_PVproduction_line(
            csv_file=PVprod_csv_file, 
            scen_incl_list= ['pvalloc_LRG7_fixpv2023_max_kev', 
                                'pvalloc_LRG7_fixpv2023_max_nokev'],
            n_iter_range_list= niter_range_BUsing,
            export_name='03_line_PVproduction_0_Def_takenfeedin',
            y_col='feedin_atnode_taken_kW',
            y_scaling= 1e6,
            y_label='Agg. Feed-in (GWh)',
            title='Agg. Feed-in - Default',
            # value_label_iters=False,   # None = no point-value tags (see show_value_labels)
        )


    #%% PVProd Line ==========================================================
    
    def plot_PVprod_BU_wrapper(plotter , plot_width = None, plot_height = None,
                                  n_iter_range_list_func = None, 
                                  show_value_lables = None, 
                                  export_name_prefix = None,
                                  ):
        
        plotter_func = plotter.copy()
        plotter_func.plot_width  = 8 if plot_width is None else plot_width
        plotter_func.plot_height = 4 if plot_height is None else plot_height
        n_iter_range_list_func = [ 6, 7, 8, 9, 10, 11, 12, ] if n_iter_range_list_func is None else n_iter_range_list_func

        # point-value tags on the lines: False = off (labels kept in code, just not drawn)
        show_value_labels = False if show_value_lables is None else show_value_lables
        export_name_prefix = '' if export_name_prefix is None else export_name_prefix
        value_label_iters_func = n_iter_range_list_func if show_value_labels else None

        plotter_func.scen_default_linedash_marker_map = {
                'pvalloc_LRG7_fixpv2023_max_kev':   ('-', 'o'),
                'pvalloc_LRG7_fixpv2023_max_nokev': ('-', 'o'),
        }
        
        # DEF scens -----------------------------------------------------------

        scenDef_list = [
            'pvalloc_LRG7_fixpv2023_max_kev',
            'pvalloc_LRG7_fixpv2023_max_nokev',
            # 'pvalloc_LRG7_fixpv2023_rnd',
            # 'pvalloc_LRG7_preprepMay26_max_kev',
        ]
        # Exceed Feedin 
        plotter_func.plot_PVproduction_line(
            csv_file=PVprod_csv_file, 
            scen_incl_list= scenDef_list,
            n_iter_range_list= n_iter_range_list_func,
            export_name=f'{export_name_prefix}line_PVproduction_0_Def_excfeedin',
            y_col='feedin_atnode_loss_kW',
            y_scaling= 1e6,
            y_label='Agg. Excess Feed-in (GWh)',
            title='Agg. Exc Feedin - Default',
            value_label_iters=value_label_iters_func,   # None = no point-value tags (see show_value_labels)
        )
        # Taken Production
        plotter_func.plot_PVproduction_line(
            csv_file=PVprod_csv_file,
            scen_incl_list= scenDef_list,
            n_iter_range_list= n_iter_range_list_func,
            export_name=f'{export_name_prefix}line_PVproduction_0_Def_takenfeedin',
            y_col='feedin_atnode_taken_kW',
            y_scaling= 1e6,
            y_label='Aggregated Feed-in (GWh)',
            title='Agg. Feed-in - Default',
            value_label_iters=value_label_iters_func,   # None = no point-value tags (see show_value_labels)
        )
    
    def plot_PVprod_all_SUBS_wrapper(plotter , plot_width = None, plot_height = None,
                                      n_iter_range_list_func = None, 
                                      show_value_lables = None, 
                                      export_name_prefix = None,
                                      ):
            
            plotter_func = plotter.copy()
            plotter_func.plot_width  = 8 if plot_width is None else plot_width
            plotter_func.plot_height = 4 if plot_height is None else plot_height
            n_iter_range_list_func = [ 6, 7, 8, 9, 10, 11, 12, ] if n_iter_range_list_func is None else n_iter_range_list_func
    
            # point-value tags on the lines: False = off (labels kept in code, just not drawn)
            show_value_labels = False if show_value_lables is None else show_value_lables
            export_name_prefix = '' if export_name_prefix is None else export_name_prefix
            value_label_iters_func = n_iter_range_list_func if show_value_labels else None
    
            plotter_func.scen_default_linedash_marker_map = {
                'pvalloc_LRG7_preprepMay26_max_kev':  ('dashed', ''),
                'pvalloc_LRG7_fixpv2023_max_As4p0':   ('dashed', 'o'),
                'pvalloc_LRG7_fixpv2023_max_As6p0':   ('dashed', '<'),
                'pvalloc_LRG7_fixpv2023_max_As8p0':   ('dashed', '>'),
                'pvalloc_LRG7_fixpv2023_max_Bs0p4':   ('dashed', 'o'),
                'pvalloc_LRG7_fixpv2023_max_Bs0p8':   ('dashed', '<'),
                'pvalloc_LRG7_fixpv2023_max_Cs4p4':   ('dashed', 'o'),
                'pvalloc_LRG7_fixpv2023_max_Cs4p6':   ('dashed', 'o'),
                'pvalloc_LRG7_fixpv2023_max_Cs4p8':   ('dashed', 'o'),
                'pvalloc_LRG7_fixpv2023_max_Cs6p4':   ('dashed', 'o'),
                'pvalloc_LRG7_fixpv2023_max_Cs6p6':   ('dashed', 'o'),
                'pvalloc_LRG7_fixpv2023_max_Cs6p8':   ('-.', '<'),
                'pvalloc_LRG7_fixpv2023_max_Cs8p4':   ('dashed', 'o'),
                'pvalloc_LRG7_fixpv2023_max_Cs8p6':   ('dashed', 'o'),
                'pvalloc_LRG7_fixpv2023_max_Cs8p8':   (':', '>'),
                'pvalloc_LRG7_fixpv2023_gridoptim':   ('dashed', 'o'),
            }
    
    
            # Type A subs -----------------------------------------------------------
            scenA_list = [
                'pvalloc_LRG7_fixpv2023_max_kev',
                'pvalloc_LRG7_fixpv2023_max_As4p0',
                'pvalloc_LRG7_fixpv2023_max_As6p0', 
                'pvalloc_LRG7_fixpv2023_max_As8p0', 
            ]
            # Exceed Feedin 
            plotter_func.plot_PVproduction_line(
                csv_file=PVprod_csv_file, 
                scen_incl_list= scenA_list,
                n_iter_range_list= n_iter_range_list_func,
                export_name=f'{export_name_prefix}line_PVproduction_1_Asubs_excfeedin',
                y_col='feedin_atnode_loss_kW',
                y_scaling= 1e6,
                y_label='Agg. Excess Feed-in (GWh)',
                title='Agg. Exc Feedin - Subs A',
                value_label_iters=value_label_iters_func,   # None = no point-value tags (see show_value_labels)
            )
            
            # Taken Production
            plotter_func.plot_PVproduction_line(
                csv_file=PVprod_csv_file, 
                scen_incl_list= scenA_list,
                n_iter_range_list=n_iter_range_list_func,
                export_name=f'{export_name_prefix}line_PVproduction_1_Asubs_takenfeedin',
                y_col='feedin_atnode_taken_kW',
                y_scaling= 1e6,
                y_label='Aggregated Feed-in (GWh)',
                title='Agg. Feed-in - Subs A',
                value_label_iters=value_label_iters_func,   # None = no point-value tags (see show_value_labels)
            )
    
            # Type B subs -----------------------------------------------------------
            scenB_list = [
                'pvalloc_LRG7_fixpv2023_max_kev',
                'pvalloc_LRG7_fixpv2023_max_Bs0p4',
                'pvalloc_LRG7_fixpv2023_max_Bs0p8',
            ]
            # Exceed Feedin
            plotter_func.plot_PVproduction_line(
                csv_file=PVprod_csv_file,
                scen_incl_list= scenB_list,
                n_iter_range_list= n_iter_range_list_func,
                export_name=f'{export_name_prefix}line_PVproduction_2_Bsubs_excfeedin',
                y_col='feedin_atnode_loss_kW',
                y_scaling= 1e6,
                y_label='Agg. Excess Feed-in (GWh)',
                title='Agg. Exc Feedin - Subs B',
                value_label_iters=value_label_iters_func,   # None = no point-value tags (see show_value_labels)
            )
    
            # Taken Production
            plotter_func.plot_PVproduction_line(
                csv_file=PVprod_csv_file,
                scen_incl_list= scenB_list,
                n_iter_range_list=n_iter_range_list_func,
                export_name=f'{export_name_prefix}line_PVproduction_2_Bsubs_takenfeedin',
                y_col='feedin_atnode_taken_kW',
                y_scaling= 1e6,
                y_label='Aggregated Feed-in (GWh)',
                title='Agg. Feed-in - Subs B',
                value_label_iters=value_label_iters_func,   # None = no point-value tags (see show_value_labels)
            )
    
            # Type C subs -----------------------------------------------------------
            scenC_list= [
                    'pvalloc_LRG7_fixpv2023_max_kev',
                    'pvalloc_LRG7_fixpv2023_max_Cs4p4',
                    'pvalloc_LRG7_fixpv2023_max_Cs4p6',
                    'pvalloc_LRG7_fixpv2023_max_Cs4p8',
                    'pvalloc_LRG7_fixpv2023_max_Cs6p4',
                    'pvalloc_LRG7_fixpv2023_max_Cs6p6',
                    'pvalloc_LRG7_fixpv2023_max_Cs6p8',
                    'pvalloc_LRG7_fixpv2023_max_Cs8p4',
                    'pvalloc_LRG7_fixpv2023_max_Cs8p6',
                    'pvalloc_LRG7_fixpv2023_max_Cs8p8',
                ]
    
            # Exceed Feedin
            plotter_func.plot_PVproduction_line(
                csv_file=PVprod_csv_file,
                scen_incl_list= ['pvalloc_LRG7_fixpv2023_max_kev'] + [s for s in scenC_list if 'Cs4p' in s], 
                n_iter_range_list= n_iter_range_list_func,
                export_name=f'{export_name_prefix}line_PVproduction_3_Cs4subs_excfeedin',
                y_col='feedin_atnode_loss_kW',
                y_scaling= 1e6,
                y_label='Agg. Excess Feed-in (GWh)',
                title='Agg. Exc Feedin - Subs C',
                value_label_iters=value_label_iters_func,   # None = no point-value tags (see show_value_labels)
            )
            plotter_func.plot_PVproduction_line(
                csv_file=PVprod_csv_file,
                scen_incl_list= ['pvalloc_LRG7_fixpv2023_max_kev'] + [s for s in scenC_list if 'Cs6p' in s] ,
                n_iter_range_list= n_iter_range_list_func,
                export_name=f'{export_name_prefix}line_PVproduction_3_Cs6subs_excfeedin',
                y_col='feedin_atnode_loss_kW',
                y_scaling= 1e6,
                y_label='Agg. Excess Feed-in (GWh)',
                title='Agg. Exc Feedin - Subs C',
                value_label_iters=value_label_iters_func,   # None = no point-value tags (see show_value_labels)
            )
            plotter_func.plot_PVproduction_line(
                csv_file=PVprod_csv_file,
                scen_incl_list= ['pvalloc_LRG7_fixpv2023_max_kev'] + [s for s in scenC_list if 'Cs8p' in s] ,
                n_iter_range_list= n_iter_range_list_func,
                export_name=f'{export_name_prefix}line_PVproduction_3_Cs8subs_excfeedin',
                y_col='feedin_atnode_loss_kW',
                y_scaling= 1e6,
                y_label='Agg. Excess Feed-in (GWh)',
                title='Agg. Exc Feedin - Subs C',
                value_label_iters=value_label_iters_func,   # None = no point-value tags (see show_value_labels)
            )
            plotter_func.plot_PVproduction_line(
                csv_file=PVprod_csv_file,
                scen_incl_list= ['pvalloc_LRG7_fixpv2023_max_kev'] + [s for s in scenC_list if any(p in s for p in ['Cs4p8', 'Cs6p8', 'Cs8p8'])],
                n_iter_range_list= n_iter_range_list_func,
                export_name=f'{export_name_prefix}line_PVproduction_3_CsXp8_subs_excfeedin',
                y_col='feedin_atnode_loss_kW',
                y_scaling= 1e6,
                y_label='Agg. Excess Feed-in (GWh)',
                title='Agg. Exc Feedin - Subs C',
                value_label_iters=value_label_iters_func,   # None = no point-value tags (see show_value_labels)
            )
            # Taken Production
            plotter_func.plot_PVproduction_line(
                csv_file=PVprod_csv_file,
                scen_incl_list= ['pvalloc_LRG7_fixpv2023_max_kev'] + [s for s in scenC_list if any(p in s for p in ['Cs4p8', 'Cs6p8', 'Cs8p8'])] ,
                n_iter_range_list= n_iter_range_list_func,
                export_name=f'{export_name_prefix}line_PVproduction_3_CsXp8_subs_takenfeedin',
                y_col='feedin_atnode_taken_kW',
                y_scaling= 1e6,
                y_label='Agg. Feed-in (GWh)',
                title='Agg. Feed-in - Subs C',
                value_label_iters=value_label_iters_func,   # None = no point-value tags (see show_value_labels)
            )
        
    def plot_PVprod_MainSelection_wrapper(plotter , 
                                                 plot_width = None, plot_height = None,
                                                 n_iter_range_list_func = None, 
                                                 show_value_lables = None,
                                                 export_name_prefix = None,
                                                 ):
            plotter_func = plotter.copy()
            plotter_func.plot_width  = 8 if plot_width is None else plot_width
            plotter_func.plot_height = 4 if plot_height is None else plot_height
            n_iter_range_list_func = [ 6, 7, 8, 9, 10, 11, 12, ] if n_iter_range_list_func is None else n_iter_range_list_func
    
            show_value_labels = False if show_value_lables is None else show_value_lables
            export_name_prefix = '' if export_name_prefix is None else export_name_prefix
            value_label_iters_func = n_iter_range_list_func if show_value_labels else None
    
            plotter_func.scen_default_linedash_marker_map = {
                'pvalloc_LRG7_fixpv2023_max_kev':       ('-', 'o'), 
                'pvalloc_LRG7_fixpv2023_max_As8p0':     ('-', 'o'), 
                'pvalloc_LRG7_fixpv2023_max_Bs0p8':     ('-', 'o'), 
                'pvalloc_LRG7_fixpv2023_max_Cs8p8':     ('-', 'o'), 
                'pvalloc_LRG7_fixpv2023_gridoptim':     ('-', 'o'), 
            }
    
    
    
            # Main SUBS + GridOptim -----------------------------------------------------------
    
            main_scen_select_list = [
                'pvalloc_LRG7_fixpv2023_max_kev', 
                'pvalloc_LRG7_fixpv2023_max_As8p0', 
                'pvalloc_LRG7_fixpv2023_max_Bs0p8', 
                'pvalloc_LRG7_fixpv2023_max_Cs8p8', 
                # 'pvalloc_LRG7_fixpv2023_gridoptim',
                # 'pvalloc_LRG7_fixpv2023_max_Cs4p8', 
                ]
            # Exceed Feedin
            plotter_func.plot_PVproduction_line(
                csv_file=PVprod_csv_file, 
                scen_incl_list= main_scen_select_list,
                n_iter_range_list= n_iter_range_list_func,
                export_name=f'{export_name_prefix}line_PVproductio_main_excfeedin',
                y_col='feedin_atnode_loss_kW',
                y_scaling= 1e6,
                y_label='Agg. Excess Feed-in (GWh)',
                title='Agg. Exc Feedin',
                value_label_iters=value_label_iters_func,   # None = no point-value tags (see show_value_labels)
            )
            # Taken Production
            plotter_func.plot_PVproduction_line(
                csv_file=PVprod_csv_file, 
                scen_incl_list= main_scen_select_list,
                n_iter_range_list= n_iter_range_list_func,
                export_name=f'{export_name_prefix}line_PVproduction_main_takenfeedin',
                y_col='feedin_atnode_taken_kW',
                y_scaling= 1e6,
                y_label='Agg. Feed-in (GWh)',
                title='Agg. Feed-in',
                value_label_iters=value_label_iters_func,   # None = no point-value tags (see show_value_labels)
            )
        
    def plot_PVprod_Main_GridOpt_wrapper(plotter, 
                                                 plot_width = None, plot_height = None,
                                                 n_iter_range_list_func = None, 
                                                 show_value_lables = None,
                                                 export_name_prefix = None,
                                                 ):
            plotter_func = plotter.copy()
            plotter_func.plot_width  = 8 if plot_width is None else plot_width
            plotter_func.plot_height = 4 if plot_height is None else plot_height
            n_iter_range_list_func = [ 6, 7, 8, 9, 10, 11, 12, ] if n_iter_range_list_func is None else n_iter_range_list_func
    
            show_value_labels = False if show_value_lables is None else show_value_lables
            export_name_prefix = '' if export_name_prefix is None else export_name_prefix
            value_label_iters_func = n_iter_range_list_func if show_value_labels else None
    
    
            # Main SUBS + Rnd GridOptim -----------------------------------------------------------
            scen_list1 = [
                'pvalloc_LRG7_fixpv2023_max_kev', 
                # 'pvalloc_LRG7_fixpv2023_max_As8p0', 
                'pvalloc_LRG7_fixpv2023_max_Bs0p8', 
                'pvalloc_LRG7_fixpv2023_max_Cs8p8', 
                # 'pvalloc_LRG7_fixpv2023_max_Cs4p8', 
                # 'pvalloc_LRG7_fixpv2023_rnd',
                'pvalloc_LRG7_fixpv2023_gridoptim',
                ]
            # Exceed Feedin
            plotter_func.plot_PVproduction_line(
                csv_file=PVprod_csv_file, 
                scen_incl_list= scen_list1,
                n_iter_range_list= n_iter_range_list_func,
                export_name=f'{export_name_prefix}line_PVproduction_main_gridopt_excfeedin',
                y_col='feedin_atnode_loss_kW',
                y_scaling= 1e6,
                y_label='Agg. Excess Feed-in (GWh)',
                title='Agg. Exc Feedin',
                value_label_iters=value_label_iters_func,   # None = no point-value tags (see show_value_labels)
            )
            # Taken Production
            plotter_func.plot_PVproduction_line(
                csv_file=PVprod_csv_file, 
                scen_incl_list= scen_list1,
                n_iter_range_list= n_iter_range_list_func,
                export_name=f'{export_name_prefix}line_PVproduction_main_gridopt_takenfeedin',
                y_col='feedin_atnode_taken_kW',
                y_scaling= 1e6,
                y_label='Agg. Feed-in (GWh)',
                title='Agg. Feed-in',
                value_label_iters=value_label_iters_func,   # None = no point-value tags (see show_value_labels)
            )

    def plot_PVprod_all_SUBS_HOY_wrapper(plotter,
                                    plot_width = None, 
                                    plot_height = None,
                                    n_iter_range_list_func = None,
                                    show_value_lables = None,
                                    export_name_prefix = None,
                                    ):
            
            plotter_func = plotter.copy()
            plotter_func.plot_width  = 8 if plot_width is None else plot_width
            plotter_func.plot_height = 4 if plot_height is None else plot_height
            n_iter_range_list_func = [ 6, 7, 8, 9, 10, 11, 12, ] if n_iter_range_list_func is None else n_iter_range_list_func
    
            show_value_labels = False if show_value_lables is None else show_value_lables
            export_name_prefix = '' if export_name_prefix is None else export_name_prefix
            value_label_iters_func = n_iter_range_list_func if show_value_labels else None
    
    
            # scen list -----------------------------------------------------------
            plotter_func.scen_default_color_map = {
                #   'pvalloc_LRG7_hoypv2023_max_kev':           (130,  25,  35),    # dark red
                'pvalloc_LRG7_fixpv2023_max_kev':           (200,  50,  50),    # red
                'pvalloc_LRG7_fixpv2023_max_As8p0':         (240, 165,  40),    # MAIN orange (yellowish)
                'pvalloc_LRG7_fixpv2023_max_Bs0p8':         ( 60, 160,  90),    # MAIN green
                'pvalloc_LRG7_fixpv2023_max_Cs8p8':         ( 40,  90, 190),    # MAIN blue

                'pvalloc_LRG7_hoypv2023_max_kev':           (200,  50,  50),    # red
                'pvalloc_LRG7_hoypv2023_max_As8p0':         (240, 165,  40),    # MAIN orange (yellowish)
                'pvalloc_LRG7_hoypv2023_max_Bs0p8':         ( 60, 160,  90),    # MAIN green
                'pvalloc_LRG7_hoypv2023_max_Cs8p8':         ( 40,  90, 190),    # MAIN blue

                # scen_list2: the fixpv2023 blue ramp was too close to tell apart here (dE 5), so the C variants use
                #   distinct cool hues around MAIN blue Cs8p8. Checked with the dataviz validator on all pairs, light bg:
                #   normal-vision dE >= 17.9, protan/deutan dE >= 11.2, all >= 3:1 contrast on white.
                #   pY = 8: blue / periwinkle / plum;  pY = 6: teal / pink.
                # 'pvalloc_LRG7_hoypv2023_max_Cs4p8':         (  0, 140, 210),    # azure
                # 'pvalloc_LRG7_hoypv2023_max_Cs6p6':         ( 90, 135, 215),    # mid blue
                # 'pvalloc_LRG7_hoypv2023_max_Cs6p8':         ( 20,  45, 120),    # navy
                # 'pvalloc_LRG7_hoypv2023_max_Cs8p6':         ( 65, 110, 200),    # blue
                'pvalloc_LRG7_hoypv2023_max_Cs4p8':         (123,  46, 118),    # plum
                'pvalloc_LRG7_hoypv2023_max_Cs6p6':         (  0, 138, 110),    # teal
                'pvalloc_LRG7_hoypv2023_max_Cs6p8':         (132, 127, 252),    # periwinkle
                'pvalloc_LRG7_hoypv2023_max_Cs8p6':         (217,  94, 177),    # pink

                # scen_list3
                'pvalloc_LRG7_hoypv2023_max_nokev':         (  0, 138, 110),    # teal
                'pvalloc_LRG7_hoypv2025_max_kev':           (132, 127, 252),    # periwinkle
                'pvalloc_LRG7_fixpv2025_max_kev':           (217,  94, 177),    # pink
            }
            plotter_func.scen_default_linedash_marker_map = {
                'pvalloc_LRG7_fixpv2023_max_kev':           ('solid', 'o'),
                'pvalloc_LRG7_fixpv2023_max_As8p0':         ('solid', 'o'),
                'pvalloc_LRG7_fixpv2023_max_Bs0p8':         ('solid', 'o'),
                'pvalloc_LRG7_fixpv2023_max_Cs8p8':         ('solid', 'o'),

                # 'pvalloc_LRG7_hoypv2023_max_kev':           ('dashed', '^'),
                'pvalloc_LRG7_hoypv2023_max_As8p0':         ('dashed', '^'),
                'pvalloc_LRG7_hoypv2023_max_Bs0p8':         ('dashed', '^'),
                'pvalloc_LRG7_hoypv2023_max_Cs8p8':         ('dashed', '^'),

                # scen_list2: one marker per C variant. Cs6p6 / Cs8p6 and Cs6p8 / Cs8p8 end on the same values,
                #   so within each pair the s8 line is dashed and the other solid: both stay visible where they overlap.
                'pvalloc_LRG7_hoypv2023_max_Cs4p8':         ('dashed',  'D'),
                'pvalloc_LRG7_hoypv2023_max_Cs6p6':         ('dashed',  's'),
                'pvalloc_LRG7_hoypv2023_max_Cs6p8':         ('dashed',  'o'),
                'pvalloc_LRG7_hoypv2023_max_Cs8p6':         ('dashed', 'v'),

                'pvalloc_LRG7_hoypv2023_max_kev':           ('dashed', 's'),
                'pvalloc_LRG7_hoypv2023_max_nokev':         ('dashed', 'D'),
                'pvalloc_LRG7_hoypv2025_max_kev':           ('dashed', 'v'), 
            }

            scen_list1 = [
                'pvalloc_LRG7_fixpv2023_max_kev',
                'pvalloc_LRG7_fixpv2023_max_As8p0',
                'pvalloc_LRG7_fixpv2023_max_Bs0p8',
                'pvalloc_LRG7_fixpv2023_max_Cs8p8',

                'pvalloc_LRG7_hoypv2023_max_kev', 
                'pvalloc_LRG7_hoypv2023_max_As8p0', 
                'pvalloc_LRG7_hoypv2023_max_Bs0p8', 
                'pvalloc_LRG7_hoypv2023_max_Cs8p8', 
            ]

            scen_list2 = [
                # 'pvalloc_LRG7_hoypv2023_max_kev', 
                'pvalloc_LRG7_hoypv2023_max_Cs4p8', 
                'pvalloc_LRG7_hoypv2023_max_Cs6p8', 
                'pvalloc_LRG7_hoypv2023_max_Cs8p8', 
                ]
            scen_list3 = [
                'pvalloc_LRG7_hoypv2023_max_Cs6p6', 
                'pvalloc_LRG7_hoypv2023_max_Cs8p6', 
            ]
            scen_list4 = [
                'pvalloc_LRG7_hoypv2023_max_Cs6p6', 
                'pvalloc_LRG7_hoypv2023_max_Cs6p8', 
            ]
            scen_list5 = [
                'pvalloc_LRG7_fixpv2023_max_kev',
                'pvalloc_LRG7_hoypv2023_max_kev',
                'pvalloc_LRG7_hoypv2023_max_nokev',
                'pvalloc_LRG7_fixpv2025_max_kev', 
                'pvalloc_LRG7_hoypv2025_max_kev', 
            ]

            exportname_list_dict = {
                f'{export_name_prefix}line_PVproduction_mainhoypv2023_excfeedin': scen_list1,
                f'{export_name_prefix}line_PVproduction_mainhoypv2023_subCp8_excfeedin': scen_list2,
                f'{export_name_prefix}line_PVproduction_mainhoypv2023_subCsXp6_excfeedin': scen_list3,
                f'{export_name_prefix}line_PVproduction_mainhoypv2023_subCs6pX_excfeedin': scen_list4,
                f'{export_name_prefix}line_PVproduction_mainhoypv2023_various_excfeedin': scen_list5,
            }
            for export_name_X, list_X in exportname_list_dict.items():
                # Exceed Feedin
                plotter_func.plot_PVproduction_line(
                    csv_file=PVprod_csv_file, 
                    scen_incl_list= list_X,
                    n_iter_range_list= n_iter_range_list_func,
                    export_name= export_name_X,
                    y_col='feedin_atnode_loss_kW',
                    y_scaling= 1e6,
                    y_label='Agg. Excess Feed-in (GWh)',
                    title='Agg. Exc Feedin',
                    value_label_iters=value_label_iters_func,   # None = no point-value tags (see show_value_labels)
                )


    def plot_PVprod_HOYvsFIX_wrapper(plotter,
                                         plot_width = None, plot_height = None,
                                         n_iter_range_list_func = None, 
                                         show_value_lables = None,
                                         export_name_prefix = None,
                                         ):
            plotter_func = plotter.copy()
            plotter_func.plot_width  = 8 if plot_width is None else plot_width
            plotter_func.plot_height = 4 if plot_height is None else plot_height
            n_iter_range_list_func = [ 6, 7, 8, 9, 10, 11, 12, ] if n_iter_range_list_func is None else n_iter_range_list_func
    
            show_value_labels = False if show_value_lables is None else show_value_lables
            export_name_prefix = '' if export_name_prefix is None else export_name_prefix
            value_label_iters_func = n_iter_range_list_func if show_value_labels else None
    
    
            # Main SUBS + Rnd GridOptim -----------------------------------------------------------
            # scen_list_hoyvsfix = [
            #     'pvalloc_LRG7_fixpv2023_max_kev', 
            #     # 'pvalloc_LRG7_hoypv2023_max_kev', 
            #     # 'pvalloc_LRG7_fixpv2023_max_As8p0',
            #     # 'pvalloc_LRG7_hoypv2023_max_As8p0',
            #     # 'pvalloc_LRG7_fixpv2023_max_Bs0p8',
            #     # 'pvalloc_LRG7_hoypv2023_max_Bs0p8',
            #     'pvalloc_LRG7_fixpv2023_max_Cs6p6', 
            #     'pvalloc_LRG7_hoypv2023_max_Cs6p6',
            #     'pvalloc_LRG7_fixpv2023_max_Cs6p8', 
            #     'pvalloc_LRG7_hoypv2023_max_Cs6p8',
            #     'pvalloc_LRG7_fixpv2023_max_Cs8p6', 
            #     'pvalloc_LRG7_hoypv2023_max_Cs8p6',
            #     'pvalloc_LRG7_fixpv2023_max_Cs8p8', 
            #     'pvalloc_LRG7_hoypv2023_max_Cs8p8',
            #     # 'pvalloc_LRG7_fixpv2023_max_nokev',
            #     # 'pvalloc_LRG7_hoypv2023_max_nokev', 
            #     ]
            suffix_list = ['kev', 'As8p0', 'Bs0p8','Cs6p6', 'Cs6p8', 'Cs8p6', 'Cs8p8']
            for sufx in suffix_list:
                scen_sublist = [
                    'pvalloc_LRG7_fixpv2023_max_kev',
                    f'pvalloc_LRG7_fixpv2023_max_{sufx}', 
                    f'pvalloc_LRG7_hoypv2023_max_{sufx}',
                ]
                # Exceed Feedin
                plotter_func.plot_PVproduction_line(
                    csv_file=PVprod_csv_file, 
                    scen_incl_list= scen_sublist,
                    n_iter_range_list= n_iter_range_list_func,
                    export_name=f'{export_name_prefix}line_PVproduction_hoyvsfix{sufx}_excfeedin',
                    y_col='feedin_atnode_loss_kW',
                    y_scaling= 1e6,
                    y_label='Agg. Excess Feed-in (GWh)',
                    title='Agg. Exc Feedin',
                    value_label_iters=value_label_iters_func,   # None = no point-value tags (see show_value_labels)
                )
                # # Taken Production
                # plotter_func.plot_PVproduction_line(
                #     csv_file=PVprod_csv_file, 
                #     scen_incl_list= scen_sublist,
                #     n_iter_range_list= n_iter_range_list_func,
                #     export_name=f'{export_name_prefix}line_PVproduction_6_hoyvsfix{sufx}_takenfeedin',
                #     y_col='feedin_atnode_taken_kW',
                #     y_scaling= 1e6,
                #     y_label='Agg. Feed-in (GWh)',
                #     title='Agg. Feed-in',
                #     value_label_iters=value_label_iters_func,   # None = no point-value tags (see show_value_labels)
                # )
    

    def plot_PVprod_WeatherRobustness_wrapper(plotter, 
                                                 plot_width = None, plot_height = None,
                                                 n_iter_range_list_func = None, 
                                                 show_value_lables = None,
                                                 export_name_prefix = None,
                                                 ):
            plotter_func = plotter.copy()
            plotter_func.plot_width  = 8 if plot_width is None else plot_width
            plotter_func.plot_height = 4 if plot_height is None else plot_height
            n_iter_range_list_func = [ 6, 7, 8, 9, 10, 11, 12, ] if n_iter_range_list_func is None else n_iter_range_list_func
    
            show_value_labels = False if show_value_lables is None else show_value_lables
            export_name_prefix = '' if export_name_prefix is None else export_name_prefix
            value_label_iters_func = n_iter_range_list_func if show_value_labels else None
    
    
            # colours: red ramp by weather year (scen_default_color_map); it only stays distinct at full opacity
            plotter_func.line_opacity = 1.0
            # BU = reference (solid, no marker); weather years dashed, one marker each (neighbouring ramp steps are close in colour)
            plotter_func.scen_default_linedash_marker_map = {
                'pvalloc_LRG7_fixpv2023_max_kev':         ('solid',  ''),
                'pvalloc_LRG7_fixpv2023_w2019_max_kev':   ('dashed', 'o'),
                'pvalloc_LRG7_fixpv2023_w2020_max_kev':   ('dashed', 's'),
                'pvalloc_LRG7_fixpv2023_w2021_max_kev':   ('dashed', '^'),
                'pvalloc_LRG7_fixpv2023_w2023_max_kev':   ('dashed', 'D'),
            }
            # legend label: BU runs on weather year 2022, name it so the year sequence in the legend is complete
            plotter_func.simple_scen_name_mapping = {**plotter_func.simple_scen_name_mapping,
                                                     'pvalloc_LRG7_fixpv2023_max_kev': 'BU-W2022'}

            # Main SUBS + Rnd GridOptim -----------------------------------------------------------
            # scen_list1 = [                                    # replaced: chronological order, so the legend reads as the light -> dark ramp
            #     'pvalloc_LRG7_fixpv2023_max_kev',
            #     'pvalloc_LRG7_fixpv2023_w2019_max_kev',
            #     'pvalloc_LRG7_fixpv2023_w2020_max_kev'
            #     'pvalloc_LRG7_fixpv2023_w2021_max_kev',
            #     'pvalloc_LRG7_fixpv2023_w2023_max_kev',
            #     ]
            scen_list1 = [
                'pvalloc_LRG7_fixpv2023_w2019_max_kev',
                'pvalloc_LRG7_fixpv2023_w2020_max_kev',
                'pvalloc_LRG7_fixpv2023_w2021_max_kev',
                'pvalloc_LRG7_fixpv2023_max_kev',           # weather year 2022
                'pvalloc_LRG7_fixpv2023_w2023_max_kev',
                ]
            # Exceed Feedin
            plotter_func.plot_PVproduction_line(
                csv_file=PVprod_csv_file, 
                scen_incl_list= scen_list1,
                n_iter_range_list= n_iter_range_list_func,
                export_name=f'{export_name_prefix}line_PVproduction_weaterrobustness_excfeedin',
                y_col='feedin_atnode_loss_kW',
                y_scaling= 1e6,
                y_label='Agg. Excess Feed-in (GWh)',
                title='Agg. Exc Feedin',
                value_label_iters=value_label_iters_func,   # None = no point-value tags (see show_value_labels)
            )
            # Taken Production
            plotter_func.plot_PVproduction_line(
                csv_file=PVprod_csv_file, 
                scen_incl_list= scen_list1,
                n_iter_range_list= n_iter_range_list_func,
                export_name=f'{export_name_prefix}line_PVproduction_weaterrobustness_takenfeedin',
                y_col='feedin_atnode_taken_kW',
                y_scaling= 1e6,
                y_label='Agg. Feed-in (GWh)',
                title='Agg. Feed-in',
                value_label_iters=value_label_iters_func,   # None = no point-value tags (see show_value_labels)
            )

    def plot_PVprod_MiscRobustness_wrapper(plotter, 
                                                 plot_width = None, plot_height = None,
                                                 n_iter_range_list_func = None, 
                                                 show_value_lables = None,
                                                 export_name_prefix = None,
                                                 ):
            plotter_func = plotter.copy()
            plotter_func.plot_width  = 8 if plot_width is None else plot_width
            plotter_func.plot_height = 4 if plot_height is None else plot_height
            n_iter_range_list_func = [ 6, 7, 8, 9, 10, 11, 12, ] if n_iter_range_list_func is None else n_iter_range_list_func
    
            show_value_labels = False if show_value_lables is None else show_value_lables
            export_name_prefix = '' if export_name_prefix is None else export_name_prefix
            value_label_iters_func = n_iter_range_list_func if show_value_labels else None
    
    
            # colours: red ramp by weather year (scen_default_color_map); it only stays distinct at full opacity
            plotter_func.line_opacity = 1.0
            # BU = reference (solid, no marker); weather years dashed, one marker each (neighbouring ramp steps are close in colour)
            plotter_func.scen_default_linedash_marker_map = {
                'pvalloc_LRG7_fixpv2023_max_kev':                       ('solid',  ''),
                'pvalloc_LRG7_fixpv2023_max_nokev':                     ('dashed', 'o'),        
                'pvalloc_LRG7_fixpv2023_rnd':                           ('dashed', 's'),    
                'pvalloc_LRG7_fixpv2023_max_kev_histconstr_e40pv6':     ('dashed', '^'),   
                'pvalloc_XALL7_fixpv2023_max_kev':                      ('dashed', 'o'),                         
                'pvalloc_XALL7_fixpv2023_max_Cs8p8':                    ('dashed', 'D'),

            }
            # legend label: BU runs on weather year 2022, name it so the year sequence in the legend is complete
            # plotter_func.simple_scen_name_mapping = {**plotter_func.simple_scen_name_mapping,
            #                                          'pvalloc_LRG7_fixpv2023_max_kev': 'BU-W2022'}

            # Main Misc -----------------------------------------------------------
            scen_list1 = [
                'pvalloc_LRG7_fixpv2023_max_kev', 
                'pvalloc_LRG7_fixpv2023_max_nokev', 
                'pvalloc_LRG7_fixpv2023_rnd', 
                'pvalloc_LRG7_fixpv2023_max_kev_histconstr_e40pv6', 
                'pvalloc_LRG7_fixpv2025_max_kev',
                'pvalloc_XALL7_fixpv2023_max_kev', 
                'pvalloc_XALL7_fixpv2023_max_Cs8p8', 
                ]
            # Exceed Feedin
            plotter_func.plot_PVproduction_line(
                csv_file=PVprod_csv_file, 
                scen_incl_list= scen_list1,
                n_iter_range_list= n_iter_range_list_func,
                export_name=f'{export_name_prefix}line_PVproduction_miscrobustness_excfeedin',
                y_col='feedin_atnode_loss_kW',
                y_scaling= 1e6,
                y_label='Agg. Excess Feed-in (GWh)',
                title='Agg. Exc Feedin',
                value_label_iters=value_label_iters_func,   # None = no point-value tags (see show_value_labels)
            )
            # Taken Production
            plotter_func.plot_PVproduction_line(
                csv_file=PVprod_csv_file, 
                scen_incl_list= scen_list1,
                n_iter_range_list= n_iter_range_list_func,
                export_name=f'{export_name_prefix}line_PVproduction_miscrobustness_takenfeedin',
                y_col='feedin_atnode_taken_kW',
                y_scaling= 1e6,
                y_label='Agg. Feed-in (GWh)',
                title='Agg. Feed-in',
                value_label_iters=value_label_iters_func,   # None = no point-value tags (see show_value_labels)
            )
    
    
    #%% endregion ==========================================================      


    #%% NPV hist ==========================================================


    #%% endregion ==========================================================      

    # ======================================================================
    # Graphs in Paper
    # ======================================================================
    PVprod_csv_file  = 'plot_agg_line_PVproduction___LRG7261210___37scen.csv'
    NPVhist_csv_file = 'plot_agg_hist_postsubsidy_NPV___LRG7261209___39scen.csv'
    NPVpredinst_csv_file = 'plot_agg_hist_postsubsidy_NPV___LRG7261221___predinst___39scen.csv'   # built houses per scen (plot_ind_hist_postsubsidy_NPV_agg_predinst); set to the stem of the HPC export


    # Standalone Graphs  ======================================================================
    
    # plotter.copy_standalone_graphs_to_presentation_dir()


    # Introductionary Graphs  ======================================================================

    plot_PVprod_all_SUBS_HOY_wrapper(plotter, export_name_prefix = '83_', plot_width= 4.2,  plot_height=3.2,)


    # single house profile  -------------------------------------------
    # - PV Profile
    # - Table with key characteristics (size, demand, roof size etc.)
    # --- plus a distribution for each metric for the appendix

    #  PV profile + demand + net feedin (HOY) for a single house
    # plotter.plot_EGID_pvprod_demand_HOY(
    #     export_name = '01_plot_EGID_HOY_pvprod_demand_feedin',
    #     plot_cols_incl_list= ['pvprod_kW', 'demand_kW', 'netfeedin_kW'],
    #     scen = 'pvalloc_LRG7_fixpv2023_max_kev',
    #     prod_rgb = (185, 150, 215),
    #     feedin_rgb = (120, 170, 235),
    #     demand_rgb = (204, 85, 0),
    #     title = 'Profiles Single House',
    #     x_label = 't (hours of year)',
    #     y_label = 'kW',
    #     y_lower_limit = -2,
    #     y_upper_padding = 1.5,
    #     plot_width_func=None,
    #     plot_height_func=None,
    #     )
        

    # BU node excess feedin from HOY to aggregated ------------------------------
    plot_PVprod_BU_HOYtoAgg_wrapper(plotter, plot_width= 4.2,  plot_height=3.2,)
    plot_PVprod_MiscRobustness_wrapper(plotter, export_name_prefix = '82_', plot_width= 4.2,  plot_height=3.2,)


    plotter.NPVhist(scen = 'pvalloc_LRG7_fixpv2023_max_kev',
                    export_name='03_NPVhist_LRG7_bu', 
                    title= 'NPV Dist. - BU',
                    csv_file         = NPVhist_csv_file,
                    npv_col          = 'NPV_uid',       # after subsidy / penalty; for BU equal to 'NPV_uid_before_subsidy'
                    npv_hist_xrange  = (-10000, 50000),
                    plot_width_func  = 5,
                    plot_height_func = 4,
                    ) # npv_hist_xrange 


    # MAIN SELECTED ======================================================================
    # Scenario Analysis (Excess Feedin, Histogramms, Charachteristics)
    # plotter.NPVhist(scen = 'pvalloc_LRG7_fixpv2023_max_nokev', export_name='NPVhist_LRG7_nosub', title= 'NPV Dist. - NOSUB', ) # npv_hist_xrange  
     
    plot_PVprod_MainSelection_wrapper(plotter, export_name_prefix = '4_',
                                      plot_width= 4.2,  plot_height=3.2,)

    plotter.NPVhist(scen = 'pvalloc_LRG7_fixpv2023_max_As8p0',
                    export_name='4_NPVhist_LRG7_Asubs',
                    title= 'NPV Dist. - As8p0',
                    csv_file         = NPVhist_csv_file,
                    npv_col          = 'NPV_uid',       # after subsidy / penalty; for BU equal to 'NPV_uid_before_subsidy'
                    npv_hist_xrange  = (-10000, 50000),
                    plot_width_func  = 5,
                    plot_height_func = 4,
                    ) # npv_hist_xrange 
    plotter.NPVhist(scen = 'pvalloc_LRG7_fixpv2023_max_Bs0p8',
                    export_name='4_NPVhist_LRG7_Bsubs',
                    title= 'NPV Dist. - Bs0p8',
                    csv_file         = NPVhist_csv_file,
                    npv_col          = 'NPV_uid',       # after subsidy / penalty; for BU equal to 'NPV_uid_before_subsidy'
                    npv_hist_xrange  = (-10000, 50000),
                    plot_width_func  = 5,
                    plot_height_func = 4,
                    ) # npv_hist_xrange
    plotter.NPVhist(scen = 'pvalloc_LRG7_fixpv2023_max_Cs8p8',
                    export_name='4_NPVhist_LRG7_Csubs',
                    title= 'NPV Dist. - Cs8p8',
                    csv_file         = NPVhist_csv_file,
                    npv_col          = 'NPV_uid',       # after subsidy / penalty; for BU equal to 'NPV_uid_before_subsidy'
                    npv_hist_xrange  = (-10000, 50000),
                    plot_width_func  = 5,
                    plot_height_func = 4,
                    ) # npv_hist_xrange

    # aggregated discounted NPV over time: every house valued with its BU NPV, so only the timing (and choice) of installations differs
    plotter.plot_welfare_aggNPV(npv_csv_file      = NPVhist_csv_file,
                                predinst_csv_file = NPVpredinst_csv_file,
                                scen_incl_list    = [
                                    'pvalloc_LRG7_fixpv2023_max_kev',
                                    'pvalloc_LRG7_fixpv2023_max_As8p0',
                                    'pvalloc_LRG7_fixpv2023_max_Bs0p8',
                                    'pvalloc_LRG7_fixpv2023_max_Cs8p8',
                                    ],
                                export_name       = '4_welfare_aggNPV_main',
                                default_scen      = 'pvalloc_LRG7_fixpv2023_max_kev',
                                interest_rate     = 0.015,
                                plot_width_func   = 4.2,
                                plot_height_func  = 3.2,
                                )

    plot_PVprod_Main_GridOpt_wrapper(plotter, export_name_prefix = '5_',
                                    #  n_iter_range_list_func = [ n for n in range(1, 12) ], 
                                         plot_width= 4.2,  plot_height=3.2,)
    
    plot_PVprod_HOYvsFIX_wrapper(plotter, export_name_prefix = '6_',
                                 plot_width= 4.2,  plot_height=3.2,)

    plot_PVprod_WeatherRobustness_wrapper(plotter, export_name_prefix = '81_',
                                          plot_width= 4.2,  plot_height=3.2,)

    plot_PVprod_MiscRobustness_wrapper(plotter, export_name_prefix = '82_', plot_width= 4.2,  plot_height=3.2,)

    plot_PVprod_all_SUBS_HOY_wrapper(plotter, export_name_prefix = '83_', plot_width= 4.2,  plot_height=3.2,)


    # characteristics all main subs => VISUAL
    # excess feedin -> hoy to pvprod line graph VISUAL
    # worst week - (as in WCERE -> VISUAL)
    # NPV histogramm  => POSTANALYSIS


    # characteristics of nodes with congestion? 
    # - which nodes + share to total nodes?
    # - characteristics of problematic nodes
    # --- number of houses                          \
    # --- class of houses (single, double, multi)    |
    # --- heatpump houses                            | - all relative to average number per nodes
    # --- living area                                |
    # --- roof surface                              /

    




    # ======================================================================
    # Appendix and or Exploration 
    # ======================================================================

    # PVprod_csv_file = 'plot_agg_line_PVproduction___LRG7261112___31scen.csv'


    # COMPARISON - Excess Feedin + PV Production tables ===========================================
    plot_PVprod_all_SUBS_wrapper(plotter, export_name_prefix = '3_',
                                 plot_width= 4.8,  plot_height=5.2, )

    


    print(f'\n*************************\n**** end plots {__file__} ****\n*************************\n')


if False:


    print('-')
    # AGG CSV - based plots ======================================================================

    def plot_PVprod_SUBS_OPT_wrapper(plotter_func, plot_width = 8, plot_height = 4):
        
        plotter_func = plotter.copy()
        plotter_func.plot_width  = plot_width
        plotter_func.plot_height = plot_height


        print(' = SUBs case =====================')
        plotter_func.plot_PVproduction_line(
            csv_file= PVprod_csv_file,
            scen_incl_list=[
                'pvalloc_LRG3_max',
                'pvalloc_LRG3_max_sAs8p0',
                'pvalloc_LRG3_max_sBs0p8',
                'pvalloc_LRG3_max_sCs6p8',
                ],
            n_iter_range_list=[5,  6, 7, 8, 9, 10, 11, 12, ],
            export_name='line_PVproduction_bauABC_excfeedin',
            y_col='feedin_atnode_loss_kW',
            y_scaling= 1e6 ,
            y_label='Agg. Excess Feed-in (GWh)',
            title='Agg. Exc Feedin',
        )
        plotter_func.plot_PVproduction_line(
            csv_file= PVprod_csv_file,
            scen_incl_list=[
                'pvalloc_LRG3_max',
                'pvalloc_LRG3_max_sAs8p0',
                'pvalloc_LRG3_max_sBs0p8',
                'pvalloc_LRG3_max_sCs6p8',
                ],
            n_iter_range_list=[5,  6, 7, 8, 9, 10, 11, 12, ],
            export_name='line_PVproduction_bauABC_feedin',
            y_col='feedin_atnode_taken_kW',
            y_scaling= 1e6,    
            y_label='Aggregated Feed-in (GWh)',
            title='Agg. Feed-in',

        )


        print(' = GridOptim case =====================')
        plotter_func.plot_PVproduction_line(
            csv_file= PVprod_csv_file,
            scen_incl_list=[
                'pvalloc_LRG3_max',
                'pvalloc_LRG3_max_sBs0p8',
                'pvalloc_LRG3_max_sCs6p8',
                # 'pvalloc_LRG3_max_sCs4p6',
                'pvalloc_LRG3_max_gridoptim',
                ],
            n_iter_range_list=[5,  6, 7, 8, 9, 10, 11, 12, ],
            export_name='line_PVproduction_gridoptim_excfeedin',
            y_col='feedin_atnode_loss_kW',
            y_scaling= 1e6,
            y_label='Agg. Excess Feed-in (GWh)',
            title='Agg. Exc Feedin',
        )
        plotter_func.plot_PVproduction_line(
            csv_file= PVprod_csv_file,
            scen_incl_list=[
                'pvalloc_LRG3_max',
                'pvalloc_LRG3_max_sBs0p8',
                'pvalloc_LRG3_max_sCs6p8',
                # 'pvalloc_LRG3_max_sCs4p6',
                'pvalloc_LRG3_max_gridoptim',
                ],
            n_iter_range_list=[5,  6, 7, 8, 9, 10, 11, 12, ],
            export_name='line_PVproduction_gridoptim_feedin',
            y_col='feedin_atnode_taken_kW',
            y_scaling= 1e6,    
            y_label='Aggregated Feed-in (GWh)',
            title='Agg. Feed-in',
        )

    plot_PVprod_SUBS_OPT_wrapper(plotter, plot_width= 4.8, plot_height= 5.2)




    # SCEN - individual tables + data ======================================================================
    if False: 
        
        # plotter.plot_width      = 6.3
        # plotter.plot_height     = 3.6
        plotter.plot_width      = 4.1
        plotter.plot_height     = 2.4

        plotter.plot_EGID_pvprod_demand_HOY(export_name = 'plot_EGID_HOY_pvprod',
                                            plot_cols_incl_list= ['pvprod_kW'],)
        plotter.plot_EGID_pvprod_demand_HOY(export_name = 'plot_EGID_HOY_pvprod_demand',
                                            plot_cols_incl_list= ['pvprod_kW', 'demand_kW'],)
        plotter.plot_EGID_pvprod_demand_HOY(export_name = 'plot_EGID_HOY_pvprod_demand_feedin',
                                        plot_cols_incl_list= ['pvprod_kW', 'demand_kW', 'netfeedin_kW'],)


        # plotter.get_single_values(
        #     csv_file='plot_agg_line_PVproduction___export_plot_data___14scen.csv',
        #     scen_incl_list=[
        #     #     'pvalloc_LRG3_max_1hll',
        #     #     'pvalloc_LRG3_max_1hll_sCs4p6',
        #            'DEV_pvalloc_29nbfs_LRG_max_OLDpreprep',
        #            'DEV_pvalloc_29nbfs_LRG_max_sCs4p6_OLDpreprep',
        #         ],
        #         n_iter_range_list=[20,],

        # )
        

        plotter.plot_width      = 4
        plotter.plot_height     = 3
        plotter.NPVhist( scen = 'pvalloc_LRG3_max',             export_name='NPVhist_LRG3_max', title= 'NPV Distribution 30Rp/kWh',  npv_hist_xrange=(-15e3, 45e3), )

        # plotter.plot_width      = 2.8
        # plotter.plot_height     = 5.0
        plotter.plot_width      = 4.0
        plotter.plot_height     = 4.0
        plotter.NPVhist( scen = 'pvalloc_LRG3_max',             export_name='NPVhist_LRG3_max_31Rp', title= 'NPV Dist. (default 31.9 Rp/kWh)',  npv_hist_xrange=(-15e3, 45e3), )
        plotter.NPVhist( scen = 'pvalloc_LRG3_max_elecpri15RP', export_name='NPVhist_LRG3_max_15Rp',   title= 'NPV Dist. (15Rp/kWh)',  npv_hist_xrange=(-15e3, 45e3), )
        plotter.NPVhist( scen = 'pvalloc_LRG3_max_elecpri60RP', export_name='NPVhist_LRG3_max_60Rp',   title= 'NPV Dist. (60Rp/kWh)',  npv_hist_xrange=(-15e3, 12e4), )
        
        plotter.DataSampleSummary()

        # plotter.Loss_Subscost_Summary(
        #     scen_list = ['pvalloc_LRG3_max', 
        #                  'pvalloc_LRG3_max_sCs6p8',
        #     ], 
        #     n_iter_list = [4, 6, 8, ],
        # )


    print('-')
    # SCEN - individual plots  ======================================================================
    PVprod_csv_file = 'plot_agg_line_PVproduction___export_plot_data___26scen.csv'

    def plot_gridnode_HOY_wrapper(plotter , plot_width = 8, plot_height = 4):
        
        plotter_func = plotter.copy()
        plotter_func.plot_width  = plot_width
        plotter_func.plot_height = plot_height
        rgb_red     = (200, 50, 50)
        rgb_green   = (60, 180, 60)
        rgb_yellow = (200, 140, 40)
        rgb_grey  = (150, 150, 150)
        rgb_nokev    = rgb_grey

        # HOY
        plotter_func.scen_default_color_map = {
            'pvalloc_LRG3_max':          rgb_red,      # red (keep)
            'pvalloc_LRG3_max_nokev':    rgb_nokev,      # red (keep)
        }
        plotter_func.simple_scen_name_mapping = {
            'pvalloc_LRG3_max': 'Business-as-usual',
            'pvalloc_LRG3_max_nokev': 'No Subsidy',
        }
        plotter_func.plot_gridnode_HOY( 
            scen                = 'pvalloc_LRG3_max' ,
            hours_incl_list     = list(range(4920 + 3*24, 4920 + 5*24)),
            iter                = 8,
            # gridnode            = '754',
            below_threshold_rgb = rgb_green,
            above_threshold_rgb = rgb_red,
        )

        # Exceed Feedin 
        plotter_func.plot_PVproduction_line(
            csv_file=PVprod_csv_file, 
            scen_incl_list=[
                'pvalloc_LRG3_max',
                'pvalloc_LRG3_max_nokev',
                            ],            
            n_iter_range_list=[5,  6, 7, 8, 9, 10, 11, 12, ],
            export_name='line_PVproduction_bau_excfeedin',
            y_col='feedin_atnode_loss_kW',
            y_scaling= 1e6, 
            y_label='Agg. Excess Feed-in (GWh)',
            title='Agg. Exc Feedin',
        )

        # Taken Production  
        plotter_func.scen_default_color_map = {
            'pvalloc_LRG3_max':          rgb_green,     
            'pvalloc_LRG3_max_nokev':    rgb_nokev,      
        }
        plotter_func.plot_PVproduction_line(
            csv_file=PVprod_csv_file, 
            scen_incl_list=[
                'pvalloc_LRG3_max',
                'pvalloc_LRG3_max_nokev',
                            ],
            n_iter_range_list=[5,  6, 7, 8, 9, 10, 11, 12, ],
            export_name='line_PVproduction_bau_feedin',
            y_col='feedin_atnode_taken_kW',
            y_scaling= 1e6,
            y_label='Aggregated Feed-in (GWh)',
            title='Agg. Feed-in',
        )
    
    # plot_gridnode_HOY_wrapper(plotter, plot_width= 3.2, plot_height= 5.2)


    print('-')
    # AGG CSV - based plots ======================================================================

    def plot_PVprod_SUBS_OPT_wrapper(plotter_func, plot_width = 8, plot_height = 4):
        
        plotter_func = plotter.copy()
        plotter_func.plot_width  = plot_width
        plotter_func.plot_height = plot_height


        print(' = SUBs case =====================')
        plotter_func.plot_PVproduction_line(
            csv_file= PVprod_csv_file,
            scen_incl_list=[
                'pvalloc_LRG3_max',
                'pvalloc_LRG3_max_sAs8p0',
                'pvalloc_LRG3_max_sBs0p8',
                'pvalloc_LRG3_max_sCs6p8',
                ],
            n_iter_range_list=[5,  6, 7, 8, 9, 10, 11, 12, ],
            export_name='line_PVproduction_bauABC_excfeedin',
            y_col='feedin_atnode_loss_kW',
            y_scaling= 1e6 ,
            y_label='Agg. Excess Feed-in (GWh)',
            title='Agg. Exc Feedin',
        )
        plotter_func.plot_PVproduction_line(
            csv_file= PVprod_csv_file,
            scen_incl_list=[
                'pvalloc_LRG3_max',
                'pvalloc_LRG3_max_sAs8p0',
                'pvalloc_LRG3_max_sBs0p8',
                'pvalloc_LRG3_max_sCs6p8',
                ],
            n_iter_range_list=[5,  6, 7, 8, 9, 10, 11, 12, ],
            export_name='line_PVproduction_bauABC_feedin',
            y_col='feedin_atnode_taken_kW',
            y_scaling= 1e6,    
            y_label='Aggregated Feed-in (GWh)',
            title='Agg. Feed-in',

        )


        print(' = GridOptim case =====================')
        plotter_func.plot_PVproduction_line(
            csv_file= PVprod_csv_file,
            scen_incl_list=[
                'pvalloc_LRG3_max',
                'pvalloc_LRG3_max_sBs0p8',
                'pvalloc_LRG3_max_sCs6p8',
                # 'pvalloc_LRG3_max_sCs4p6',
                'pvalloc_LRG3_max_gridoptim',
                ],
            n_iter_range_list=[5,  6, 7, 8, 9, 10, 11, 12, ],
            export_name='line_PVproduction_gridoptim_excfeedin',
            y_col='feedin_atnode_loss_kW',
            y_scaling= 1e6,
            y_label='Agg. Excess Feed-in (GWh)',
            title='Agg. Exc Feedin',
        )
        plotter_func.plot_PVproduction_line(
            csv_file= PVprod_csv_file,
            scen_incl_list=[
                'pvalloc_LRG3_max',
                'pvalloc_LRG3_max_sBs0p8',
                'pvalloc_LRG3_max_sCs6p8',
                # 'pvalloc_LRG3_max_sCs4p6',
                'pvalloc_LRG3_max_gridoptim',
                ],
            n_iter_range_list=[5,  6, 7, 8, 9, 10, 11, 12, ],
            export_name='line_PVproduction_gridoptim_feedin',
            y_col='feedin_atnode_taken_kW',
            y_scaling= 1e6,    
            y_label='Aggregated Feed-in (GWh)',
            title='Agg. Feed-in',
        )

    # plot_PVprod_SUBS_OPT_wrapper(plotter, plot_width= 4.8, plot_height= 5.2)

    PVprod_csv_file = 'plot_agg_line_PVproduction___export_plot_data___26scen.csv'
    print('-')
    def plot_PVprod_DSO_wrapper(plotter_func, plot_width = 8, plot_height = 4):
        
        plotter_func = plotter.copy()
        plotter_func.plot_width  = plot_width
        plotter_func.plot_height = plot_height

        print(' = DSO react case =====================')
        plotter_func.plot_PVproduction_line(
            csv_file= PVprod_csv_file,
            scen_incl_list=[
                'pvalloc_LRG3_max',
                'pvalloc_LRG3_max_1hll',
                'pvalloc_LRG3_max_pksh',
                ],
            n_iter_range_list=[5,  6, 7, 8, 9, 10, 11, 12, ],
            export_name='line_PVproduction_DSOreact_excfeedin',
            y_col='feedin_atnode_loss_kW',
            y_scaling= 1e6,
            y_label='Agg. Excess Feed-in (GWh)',
            title='Agg. Exc Feedin',
        )
        plotter_func.plot_PVproduction_line(
            csv_file= PVprod_csv_file,
            scen_incl_list=[
                'pvalloc_LRG3_max',
                'pvalloc_LRG3_max_1hll',
                'pvalloc_LRG3_max_pksh',
                ],
            n_iter_range_list=[5,  6, 7, 8, 9, 10, 11, 12, ],
            export_name='line_PVproduction_DSOreact_feedin',
            y_col='feedin_atnode_taken_kW',
            y_scaling= 1e6,    
            y_label='Aggregated Feed-in (GWh)',
            title='Agg. Feed-in',
        )

    # plot_PVprod_DSO_wrapper(plotter, plot_width= 4.8, plot_height= 5.2)


    def plot_worstweek_wrapper(plotter_func, plot_width = 8, plot_height = 4):
        
        plotter_func = plotter.copy()
        plotter_func.plot_width  = plot_width
        plotter_func.plot_height = plot_height

        print(' = Worst week case =====================')
        # plotter_func.worstnode_worstweek(
        #     scen = 'pvalloc_LRG3_max',
        #     excess_feedin_pegid = False,
        #     export_name = 'worstnode_worstweek_total',
        #     title = 'Excess Feedin Total ("Worst Week")',
        #     plot_width_func = plot_width,
        #     plot_height_func = plot_height,
        # )
        plotter_func.worstnode_worstweek(
            scen = 'pvalloc_LRG3_max',
            excess_feedin_pegid = True,
            export_name = 'worstnode_worstweek_pegid',
            title = 'Avg. Exc. Feedin pHouse (Red: Peak Day)',
            plot_width_func = plot_width,
            plot_height_func = plot_height,
        )

        plotter_func.hist_avgloss_pEGID(
            scen = 'pvalloc_LRG3_max',
            title = 'Avg. Excess Feedin pHouse - All Nodes',
            export_name = 'hist_avgloss_pEGID',
            x_label = 'Excess Feed-in per House in 24h (kWh)',
            y_label = 'Frequency (n Nodes)',
            plot_width_func = plot_width,
            plot_height_func = plot_height,
        )

    # plot_worstweek_wrapper(plotter, plot_width= 4.8, plot_height= 5.2)
    # plot_worstweek_wrapper(plotter, plot_width = 5.0, plot_height = 2.8)




    # Inst Charact Comparison plots ===========================================================

    if True: 
        contcharacht_csv_file = 'plot_agg_hist_contcharact_newinst___export_plot_data___23scen.csv'
        # bu_contcharact_height   = 3 
        # bu_contcharact_width    = 8.5
        bu_contcharact_height   = 1.9
        bu_contcharact_width    = 4.8

        catgcharacht_csv_file = 'plot_agg_bar_catgcharact_newinst___export_plot_data___23scen.csv'
        # bu_catgcharact_height   = 2.85
        # bu_catgcharact_width    = 2.4
        bu_catgcharact_height   = 1.9
        bu_catgcharact_width    = 2.4

        print(' = Charact comparison =====================')
        # plotter = static_plotter_class()
        # plotter.plot_ind_hist_contcharact_newinst(
        #     csv_file=contcharacht_csv_file,
        #     scen_incl_list=['pvalloc_LRG3_max',
        #                     # 'pvalloc_LRG3_max_sAs8p0',
        #                     'pvalloc_LRG3_max_sBs0p8',
        #                     # 'pvalloc_LRG3_max_sCs6p8',
        #                     ],
        #     iter_incl_list=[1,
        #                     4 
        #                     # 3, 5
        #                     ],
        #     x_col_incl_list=['FLAECHE', 'GAREA'],
        #     export_name='hist_contcharact_newinst_bu',
        #     plot_height_func = bu_contcharact_height,
        #     plot_width_func  = bu_contcharact_width,
        # )
        # plotter.plot_ind_line_catgcharact_newinst(
        #     csv_file=catgcharacht_csv_file,
        #     scen_incl_list=['pvalloc_LRG3_max',
        #                     # 'pvalloc_LRG3_max_sAs8p0',
        #                     'pvalloc_LRG3_max_sBs0p8',
        #                     # 'pvalloc_LRG3_max_sCs6p8',
        #                     ],
        #     iter_incl_list=[
        #         1, 2, 3, 4, 5, 6, 
        #         # 7, 8, 9, 10, 11, 12, 13, 14, 15,
        #                       ],
        #     x_col_incl_dict={
        #         'GKLAS': {
        #             # 'single-family':['1110',], 
        #             # 'multi-family':['1121', '1122', ]
        #             '1 apart.':['1110',],
        #             '2 apart.':['1121', ],
        #             '3+ apart.':['1122', ]
        #                 },
        #         'are_typ': {
        #             'rural':['Rural',],
        #             'suburban':['Suburban',],
        #             'urban':['Urban',]
        #                     },
        #         'heatpump_TF': {
        #             'HP':['heatpump',],
        #             'no HP':['no_heatpump',]
        #                     }, 
        #         'filter_tag': {
        #             'east-west': ['eastwest_80pr', 'eastwest_70pr'],
        #             'south': ['south_50pr', 'south_40pr'],
        #         },
        #     },
        #     export_name='line_catgcharact_newinst_bu',
        #     plot_height_func = bu_catgcharact_height,
        #     plot_width_func  = bu_catgcharact_width,
        # )



# %%

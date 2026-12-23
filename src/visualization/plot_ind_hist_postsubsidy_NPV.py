# python integrated packages
import sys
import os as os
import re
import glob

# external packages
import polars as pl
import plotly.express as px
import plotly.graph_objects as go

# own modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.auxiliary_functions import checkpoint_to_logfile, print_to_logfile
from src.visualization.visual_core import VisualizationCore


class PlotIndHistPostsubsidyNPV(VisualizationCore):
    """Plot of the pvalloc_MC_algorithm stage."""

    # def plot_ind_hist_postsubsidy_NPV(self, agg_df_name: str = None, plot_show: bool = True, plot_export: bool = True):    # renamed: now also aggregates pred_inst_df (second csv)
    def plot_ind_hist_postsubsidy_NPV_agg_predinst(self, agg_df_name: str = None, plot_show: bool = True, plot_export: bool = True):
        """
        Histogram of the NPV after subsidy / penalty (NPV_uid) of every possible installation, one trace per scenario,
        plus a csv with the plotted values (one row per EGID per scenario) for static plotting.
        Second csv: every house built in the MC run (pred_inst_df), one row per EGID per scenario, for static plotting
        (e.g. static_plotter_class.plot_welfare_aggNPV).

        Source: all {mc_data_path}/pred_npv_inst_by_M/npv_df_<k>.parquet of a scenario (k = iteration of the npv update).
        - Scenarios without npv re-update (GRIDspec_reupdate_npv_df_TF = False) only hold npv_df_1.
        - Scenarios with re-update (e.g. B, C) recalculate the npv_df in every iteration for EGIDs without PV only, so the
          last version of a built EGID is its build iteration and the last version of a never-built EGID is the last iteration.
        Per EGID the row of the highest k is kept. Demand does not grow over the years (model assumption), so this latest
        NPV_uid should also be the lowest NPV_uid of the EGID across all versions (0.01 CHF tolerance). EGIDs where it is not
        are kept with their latest row, but flagged: WARNING in the log + csv columns latest_above_min_TF, NPV_uid_min_allversions.

        pred_inst csv source: {mc_data_path}/pred_inst_df.parquet of a scenario. It holds one row per roof partition and is
        cumulative (written after every iteration with all installations so far), so the final file holds every iteration and
        the copies pred_npv_inst_by_M/pred_inst_df_<k>.parquet are not needed. Collapsed to one row per house (EGID):
        iter_round (build iteration), BeginOp, build_year, NPV_uid (NPV at build, in the scenario's own run), grid_node,
        pvprod_kW / selfconsum_kW / netfeedin_kW / demand_kW (kWh per year of the house, repeated on every partition row),
        inst_power_kW (sum of dfuidPower * share_pvprod_used over the partitions), n_partitions.

        agg_df_name: file name stem of the csv (number of scenarios + 'scen.csv' are appended),
                     default 'plot_agg_hist_postsubsidy_NPV___export_plot_data___'
                     pred_inst csv: stem + 'predinst___' + number of scenarios + 'scen.csv'
        """
        checkpoint_to_logfile('plot_ind_hist_postsubsidy_NPV_agg_predinst', self.visual_sett.log_name)

        nbins        = self.visual_sett.plot_ind_hist_postsubsidy_NPV_specs['nbins']
        hist_opacity = self.visual_sett.plot_ind_hist_postsubsidy_NPV_specs['hist_opacity']
        npv_cols = [
            'EGID', 'grid_node',
            'pred_instPower', 'estim_pvinstcost_chf', 'econ_inc_chf', 'econ_spend_chf', 'disc_cashflow',
            'NPV_uid_before_subsidy', 'subs_filter_tags_chf', 'subs_nodeHC_chf', 'pena_nodeHC_chf', 'NPV_uid',
            'pvprod_kW', 'selfconsum_kW', 'netfeedin_kW', 'demand_kW',
        ]
        tol_chf = 0.01
        predinst_house_cols = ['grid_node', 'pvprod_kW', 'selfconsum_kW', 'netfeedin_kW', 'demand_kW']    # values of the house, repeated on every partition row

        fig_agg = go.Figure()
        export_plot_data_list = []
        export_predinst_list = []
        for i_scen, scen in enumerate(self.visual_sett.pvalloc_scen_list):
            # setup ----------
            if not self._set_mc_data_path_or_skip(scen):
                continue
            self.get_pvalloc_sett_output(pvalloc_scen_name = scen)
            if not (self.pvalloc_scen.run_pvalloc_mcalgorithm_TF and not self.pvalloc_scen.run_gridoptimized_orderinst_TF and not self.pvalloc_scen.run_gridoptimized_expansion_TF):
                print_to_logfile(f'\tSKIP scen (gridoptimized, not an MC scen): {scen}', self.visual_sett.log_name)
                continue

            # import all npv_df versions (only inside the MC folder: sanity_check_byEGID/ holds an npv_df_1 with other NPVs) ----------
            npv_paths = glob.glob(f'{self.visual_sett.mc_data_path}/pred_npv_inst_by_M/npv_df_*.parquet')
            if len(npv_paths) == 0:
                raise FileNotFoundError(f'plot_ind_hist_postsubsidy_NPV_agg_predinst: no npv_df_*.parquet for scen={scen} in {self.visual_sett.mc_data_path}/pred_npv_inst_by_M')

            npv_list = []
            for path in npv_paths:
                k_match = re.fullmatch(r'npv_df_(\d+)\.parquet', os.path.basename(path))
                if k_match is None:
                    raise ValueError(f'plot_ind_hist_postsubsidy_NPV_agg_predinst: file name is not npv_df_<int>.parquet (scen={scen}): {path}')
                npv_list.append(pl.read_parquet(path, columns = npv_cols).with_columns(pl.lit(int(k_match.group(1))).cast(pl.Int64).alias('npv_df_iter')))
            npv_all = pl.concat(npv_list)

            # checks ----------
            dupl = npv_all.group_by(['npv_df_iter', 'EGID']).agg(pl.len().alias('n_rows')).filter(pl.col('n_rows') > 1)
            if dupl.height > 0:
                raise ValueError(f'plot_ind_hist_postsubsidy_NPV_agg_predinst: {dupl.height} EGIDs appear more than once in the same npv_df_<k> (scen={scen}), first: {dupl.head(5).to_dicts()}')

            npv_latest = (
                npv_all.sort(['EGID', 'npv_df_iter'])
                .group_by('EGID', maintain_order = True)
                .agg(
                    pl.all().last(),
                    pl.col('NPV_uid').min().alias('NPV_uid_min_allversions'),
                    pl.len().alias('n_npv_df_versions'),
                )
            )
            # latest above lowest: flagged (log + csv column latest_above_min_TF), the latest version is kept anyway.
            # Known cause (2026-12-21, LRG7 B/C runs): houses with two roof partitions of identical STROMERTRAG get their kWp distributed
            # in arbitrary order in the npv update (pvalloc_core.py group_by without maintain_order + sort_values without tie-break),
            # so their NPV flips between two values across npv_df versions (4 of 19,934 EGIDs).
            npv_latest = npv_latest.with_columns(
                (pl.col('NPV_uid') > pl.col('NPV_uid_min_allversions') + tol_chf).alias('latest_above_min_TF'),
            )
            latest_not_min = npv_latest.filter(pl.col('latest_above_min_TF'))
            if latest_not_min.height > 0:
                # raise ValueError(                     # replaced by the WARNING below: the visualization should run through, the affected EGIDs are flagged instead
                #     f'plot_ind_hist_postsubsidy_NPV: for {latest_not_min.height} EGIDs the NPV_uid of the latest npv_df is above their lowest NPV_uid '
                #     f'across all npv_df versions (scen={scen}; demand is constant by model assumption, so the latest should be the lowest), '
                #     f'first: {latest_not_min.select(["EGID", "npv_df_iter", "NPV_uid", "NPV_uid_min_allversions"]).head(5).to_dicts()}'
                # )
                print_to_logfile(
                    f'\tWARNING {scen}: {latest_not_min.height} EGIDs with latest NPV_uid above their lowest across npv_df versions '
                    f'(latest kept, flagged in csv column latest_above_min_TF): '
                    f'{latest_not_min.select(["EGID", "npv_df_iter", "NPV_uid", "NPV_uid_min_allversions"]).head(20).to_dicts()}',
                    self.visual_sett.log_name)

            # npv_latest = npv_latest.drop('NPV_uid_min_allversions').with_columns(pl.lit(scen).alias('scen'))   # NPV_uid_min_allversions now stays in the csv next to the flag
            npv_latest = npv_latest.with_columns(pl.lit(scen).alias('scen'))
            npv_latest = npv_latest.select(['scen', 'EGID', 'grid_node', 'npv_df_iter', 'n_npv_df_versions'] + [col for col in npv_cols if col not in ['EGID', 'grid_node']]
                                           + ['NPV_uid_min_allversions', 'latest_above_min_TF'])
            export_plot_data_list.append(npv_latest)
            print_to_logfile(f'\t{scen}: {len(npv_paths)} npv_df versions, {npv_latest.height} EGIDs kept (latest version per EGID)', self.visual_sett.log_name)

            # pred_inst_df: one row per built house (the parquet holds one row per roof partition; final file = all iterations) ----------
            predinst_path = f'{self.visual_sett.mc_data_path}/pred_inst_df.parquet'
            if not os.path.exists(predinst_path):
                raise FileNotFoundError(f'plot_ind_hist_postsubsidy_NPV_agg_predinst: no pred_inst_df.parquet for scen={scen} in {self.visual_sett.mc_data_path} (no installation in this run?)')
            pred_inst_df = pl.read_parquet(predinst_path)
            info_sources = set(pred_inst_df.get_column('info_source').str.strip_chars().unique().to_list())
            if info_sources != {'alloc_algorithm'}:
                raise ValueError(f'plot_ind_hist_postsubsidy_NPV_agg_predinst: pred_inst_df of scen={scen} holds info_source {info_sources}, expected only alloc_algorithm')

            predinst_egid = (
                pred_inst_df
                .group_by('EGID', maintain_order = True)
                .agg(
                    [pl.col(col).n_unique().alias(f'n_{col}') for col in ['iter_round', 'BeginOp', 'NPV_uid']]
                    + [pl.col('iter_round').first().cast(pl.Int64), pl.col('BeginOp').first(), pl.col('NPV_uid').first()]
                    + [pl.col(col).first() for col in predinst_house_cols]
                    + [(pl.col('dfuidPower') * pl.col('share_pvprod_used')).sum().alias('inst_power_kW'),
                       pl.len().alias('n_partitions')]
                )
            )
            not_unique = predinst_egid.filter((pl.col('n_iter_round') > 1) | (pl.col('n_BeginOp') > 1) | (pl.col('n_NPV_uid') > 1))
            if not_unique.height > 0:
                raise ValueError(f'plot_ind_hist_postsubsidy_NPV_agg_predinst: {not_unique.height} houses of scen={scen} have more than one iter_round, BeginOp or NPV_uid '
                                 f'in pred_inst_df, first: {not_unique.get_column("EGID").head(5).to_list()}')

            predinst_egid = predinst_egid.with_columns(
                pl.lit(scen).alias('scen'),
                pl.col('BeginOp').str.slice(0, 4).cast(pl.Int64).alias('build_year'),
            ).select(['scen', 'EGID', 'grid_node', 'iter_round', 'BeginOp', 'build_year', 'NPV_uid', 'inst_power_kW']
                     + [col for col in predinst_house_cols if col != 'grid_node'] + ['n_partitions'])
            export_predinst_list.append(predinst_egid)
            print_to_logfile(f'\t{scen}: pred_inst_df {pred_inst_df.height} rows (roof partitions) -> {predinst_egid.height} built houses, '
                             f'iter_round {predinst_egid.get_column("iter_round").min()} to {predinst_egid.get_column("iter_round").max()}', self.visual_sett.log_name)

            # aggregate plot ----------
            fig_agg.add_trace(go.Histogram(
                x            = npv_latest.get_column('NPV_uid').to_numpy(),
                name         = f'{scen} (n={npv_latest.height})',
                opacity      = hist_opacity,
                nbinsx       = nbins,
                marker_color = px.colors.qualitative.Plotly[i_scen % len(px.colors.qualitative.Plotly)],
            ))

        if len(export_plot_data_list) == 0:
            raise ValueError(f'plot_ind_hist_postsubsidy_NPV_agg_predinst: no MC scenario with npv_df files among {self.visual_sett.pvalloc_scen_list}')


        # export AGGREGATION ----------------
        fig_agg.update_layout(
            xaxis_title = f'NPV after subsidy / penalty (CHF), interest rate: {self.pvalloc_scen.TECspec_interest_rate}, maturity: {self.pvalloc_scen.TECspec_invst_maturity} yr, weather year: {self.pvalloc_scen.WEAspec_weather_year}',
            yaxis_title = 'Frequency (EGIDs)',
            title       = f'NPV after subsidy / penalty of poss. PV installations, latest npv_df version per EGID ({len(self.visual_sett.pvalloc_scen_list)} scen)',
            barmode     = 'overlay',
            template    = 'plotly_white',
        )

        if plot_show:
            fig_agg.show()
        if plot_export:
            n_scen = len(self.visual_sett.pvalloc_scen_list)

            # html
            if os.path.exists(f'{self.visual_sett.visual_path}/plot_agg_hist_postsubsidy_NPV___{n_scen}scen.html'):
                n_agg_plots = len(glob.glob(f'{self.visual_sett.visual_path}/plot_agg_hist_postsubsidy_NPV___{n_scen}scen*.html'))
                os.rename(f'{self.visual_sett.visual_path}/plot_agg_hist_postsubsidy_NPV___{n_scen}scen.html',
                          f'{self.visual_sett.visual_path}/plot_agg_hist_postsubsidy_NPV___{n_scen}scen_{n_agg_plots}nplot.html')
            fig_agg.write_html(f'{self.visual_sett.visual_path}/plot_agg_hist_postsubsidy_NPV___{n_scen}scen.html')
            print_to_logfile(f'\texport: plot_agg_hist_postsubsidy_NPV___{n_scen}scen.html', self.visual_sett.log_name)

            # csv (plotted values, one row per EGID per scenario)
            export_plot_data_df = pl.concat(export_plot_data_list)
            os.makedirs(f'{self.visual_sett.visual_static_export_path}', exist_ok=True)
            export_df_name = 'plot_agg_hist_postsubsidy_NPV___export_plot_data___' if agg_df_name is None else agg_df_name
            if os.path.exists(f'{self.visual_sett.visual_static_export_path}/{export_df_name}{n_scen}scen.csv'):
                n_agg_plots = len(glob.glob(f'{self.visual_sett.visual_static_export_path}/{export_df_name}{n_scen}scen*.csv'))
                os.rename(f'{self.visual_sett.visual_static_export_path}/{export_df_name}{n_scen}scen.csv',
                          f'{self.visual_sett.visual_static_export_path}/{export_df_name}{n_scen}scen_{n_agg_plots}nplot.csv')
            export_plot_data_df.write_csv(f'{self.visual_sett.visual_static_export_path}/{export_df_name}{n_scen}scen.csv')
            print_to_logfile(f'\texport: {export_df_name}{n_scen}scen.csv ({export_plot_data_df.height} rows) to {self.visual_sett.visual_static_export_path}', self.visual_sett.log_name)

            # csv (built houses, one row per EGID per scenario); 'predinst___' sits before the scen count, so the rename glob of the npv csv above never matches this file
            export_predinst_df = pl.concat(export_predinst_list)
            predinst_df_name = f'{export_df_name}predinst___'
            if os.path.exists(f'{self.visual_sett.visual_static_export_path}/{predinst_df_name}{n_scen}scen.csv'):
                n_agg_plots = len(glob.glob(f'{self.visual_sett.visual_static_export_path}/{predinst_df_name}{n_scen}scen*.csv'))
                os.rename(f'{self.visual_sett.visual_static_export_path}/{predinst_df_name}{n_scen}scen.csv',
                          f'{self.visual_sett.visual_static_export_path}/{predinst_df_name}{n_scen}scen_{n_agg_plots}nplot.csv')
            export_predinst_df.write_csv(f'{self.visual_sett.visual_static_export_path}/{predinst_df_name}{n_scen}scen.csv')
            print_to_logfile(f'\texport: {predinst_df_name}{n_scen}scen.csv ({export_predinst_df.height} rows) to {self.visual_sett.visual_static_export_path}', self.visual_sett.log_name)

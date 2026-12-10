import os
import sys
import json
import numpy as np
import polars as pl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.postanalysis.post_worstnode_worstweek import _PlotExportMixin


class WelfareAcrossScen(_PlotExportMixin):
    """
    Welfare comparison between a reference scenario (BU) and examined scenarios (e.g. B, C).

    Inputs per scenario (MC folder zMC1):
      - pred_inst_df.parquet: every installation built in the MC run (one row per roof part): EGID, BeginOp (build date,
        year end), iter_round (build iteration), NPV_uid at build time.
      - npv_df rows with NPV_uid and the yearly pvprod_kW / netfeedin_kW (= kWh per year) that entered the NPV calculation.
        Where they come from depends on GRIDspec_reupdate_npv_df_TF in pvalloc_sett.json:
          False (BU): npv_df is computed once (iteration 1) and never updated -> npv_df.parquet (final) holds every house.
          True (B, C): npv_df is re-computed in every iteration for the houses without PV only -> the final npv_df lacks the
                       built houses; each built house's row is read from pred_npv_inst_by_M/npv_df_<iter_round>.parquet.
      - pvalloc_sett.json: TECspec_interest_rate, TECspec_invst_maturity, T0_year_prediction, GRIDspec_reupdate_npv_df_TF.

    Reuses the PostAnalysis attributes (data_path, dir_path_export, plot_width, plot_height, plot_dpi) and _save_figure.
    """

    def welfare_across_scen(self,
                            ref_scen = 'pvalloc_LRG7_fixpv2023_max_kev',
                            examined_scen_list: tuple = (),
                            export_name = 'welfare',
                            n_bins = 40,
                            # x_max_quantile: float | None = 0.99,         # replaced by x_range: the user picks the range
                            x_range: tuple | None = None,                # (min, max) of the histogram x axis in Rp/kWh, e.g. (0, 40); None = full data range
                            prod_rgb = (31, 119, 180),
                            feedin_rgb = (214, 39, 40),
                            hist_alpha = 0.5,
                            plot_width_func = None,
                            plot_height_func = None,):
        """
        1) Histogram (one panel per scenario, reference first): NPV per discounted lifetime kWh in Rp/kWh, once per kWh
           produced and once per kWh fed in, overlapping. Discounted lifetime kWh = kWh per year * sum_{i=1..T} (1+r)^-i,
           the same weighting the NPV uses for the yearly cash flow. Each scenario uses its own build-time NPV.
        2) Welfare table (only if examined_scen_list is not empty): every house is valued with the reference scenario's
           NPV V (from its final npv_df, built or not). Value in base-year CHF (base = T0_year_prediction):
           W = V * (1+r)^-(build_year - T0), 0 if not built. dW = W_examined - W_reference, grouped into built later /
           earlier / same year / only in reference / only in examined scenario. For a delayed house, -dW is the coupon
           V * ((1+r)^delay - 1) valued in base-year CHF.
        Returns the summary table (polars DataFrame) or None if examined_scen_list is empty.
        """
        scen_list = [ref_scen] + list(examined_scen_list)

        # per scenario: one row per built house (build year, NPV at build, kWh per year) ----------
        sett_by_scen, built_by_scen = {}, {}
        for scen in scen_list:
            scen_path = os.path.join(self.data_path, 'pvalloc', scen)
            with open(os.path.join(scen_path, 'pvalloc_sett.json'), 'r', encoding='utf-8') as f:
                sett_by_scen[scen] = json.load(f)

            pred_inst_df = pl.read_parquet(os.path.join(scen_path, 'zMC1', 'pred_inst_df.parquet'))
            info_sources = set(pred_inst_df.get_column('info_source').str.strip_chars().unique().to_list())
            if info_sources != {'alloc_algorithm'}:
                raise ValueError(f'welfare_across_scen: pred_inst_df of {scen} holds info_source {info_sources}, expected only alloc_algorithm.')
            inst = (
                pred_inst_df
                .group_by('EGID')
                .agg([
                    pl.col('BeginOp').n_unique().alias('n_beginop'),
                    pl.col('NPV_uid').n_unique().alias('n_npv'),
                    pl.col('iter_round').n_unique().alias('n_iter'),
                    pl.col('BeginOp').first().str.slice(0, 4).cast(pl.Int64).alias('build_year'),
                    pl.col('NPV_uid').first().alias('NPV_build'),
                    pl.col('iter_round').first().cast(pl.Int64).alias('iter_round'),
                ])
            )
            not_unique = inst.filter((pl.col('n_beginop') > 1) | (pl.col('n_npv') > 1) | (pl.col('n_iter') > 1)).get_column('EGID').to_list()
            if not_unique:
                raise ValueError(f'welfare_across_scen: {len(not_unique)} houses of {scen} have more than one BeginOp, NPV_uid or iter_round in pred_inst_df, e.g. {not_unique[:5]}.')

            npv_df = pl.read_parquet(os.path.join(scen_path, 'zMC1', 'npv_df.parquet'))
            if npv_df.get_column('EGID').is_duplicated().any():
                raise ValueError(f'welfare_across_scen: npv_df of {scen} holds an EGID more than once.')
            reupdate_npv_TF = sett_by_scen[scen]['GRIDspec_reupdate_npv_df_TF']
            if scen == ref_scen:
                if reupdate_npv_TF:
                    raise ValueError(f'welfare_across_scen: reference {scen} re-updates its npv_df every iteration (GRIDspec_reupdate_npv_df_TF = True): '
                                     f'its final npv_df lacks the built houses, so it cannot give the reference NPV of every house.')
                ref_value_df = npv_df.select(['EGID', pl.col('NPV_uid').alias('V')])     # reference NPV of every house, built or not

            # built = inst.drop(['n_beginop', 'n_npv']).join(npv_df.select(['EGID', 'pvprod_kW', 'netfeedin_kW']), on='EGID', how='left')     # replaced: in B / C the final npv_df lacks the built houses (see below)
            # npv_df rows (kWh per year, NPV) of the built houses: final npv_df if never re-updated (BU), else the npv_df of each house's build iteration (B, C)
            npv_cols = ['EGID', pl.col('NPV_uid').alias('NPV_npv_df'), 'pvprod_kW', 'netfeedin_kW']
            if not reupdate_npv_TF:
                npv_rows = npv_df.select(npv_cols)
            else:
                npv_rows_list = []
                for iter_round in sorted(inst.get_column('iter_round').unique().to_list()):
                    iter_path = os.path.join(scen_path, 'zMC1', 'pred_npv_inst_by_M', f'npv_df_{iter_round}.parquet')
                    if not os.path.exists(iter_path):
                        raise FileNotFoundError(f'welfare_across_scen: {scen} re-updates its npv_df every iteration, but the npv_df of build iteration {iter_round} is missing: {iter_path}')
                    egids_iter = inst.filter(pl.col('iter_round') == iter_round).get_column('EGID')
                    npv_rows_list.append(pl.read_parquet(iter_path).filter(pl.col('EGID').is_in(egids_iter)).select(npv_cols))
                npv_rows = pl.concat(npv_rows_list)

            built = inst.drop(['n_beginop', 'n_npv', 'n_iter']).join(npv_rows, on='EGID', how='left')
            missing = built.filter(pl.col('pvprod_kW').is_null()).get_column('EGID').to_list()
            if missing:
                raise ValueError(f'welfare_across_scen: {len(missing)} built houses of {scen} are missing in the npv_df of their build iteration, e.g. {missing[:5]}.')
            npv_mismatch = built.filter((pl.col('NPV_build') - pl.col('NPV_npv_df')).abs() > 0.01).get_column('EGID').to_list()
            if npv_mismatch:
                raise ValueError(f'welfare_across_scen: {len(npv_mismatch)} built houses of {scen} have an NPV at build (pred_inst_df) that differs from the NPV '
                                 f'in the npv_df their kWh come from -> kWh and NPV would not belong together, e.g. {npv_mismatch[:5]}.')
            built_by_scen[scen] = built.drop('NPV_npv_df')

        # one interest rate, lifetime and base year for all scenarios ----------
        ref_sett = sett_by_scen[ref_scen]
        r, T, t0 = float(ref_sett['TECspec_interest_rate']), int(ref_sett['TECspec_invst_maturity']), int(ref_sett['T0_year_prediction'])
        for scen in examined_scen_list:
            s = sett_by_scen[scen]
            if (float(s['TECspec_interest_rate']), int(s['TECspec_invst_maturity']), int(s['T0_year_prediction'])) != (r, T, t0):
                raise ValueError(f'welfare_across_scen: {scen} uses interest rate / lifetime / T0 '
                                 f'{s["TECspec_interest_rate"]} / {s["TECspec_invst_maturity"]} / {s["T0_year_prediction"]}, '
                                 f'reference {ref_scen} uses {r} / {T} / {t0}.')
        annuity = sum((1 + r) ** -i for i in range(1, T + 1))           # discounted lifetime kWh = kWh per year * annuity

        # 1) histogram: NPV per discounted lifetime kWh (Rp/kWh) ----------
        plot_width  = self.plot_width  if plot_width_func  is None else plot_width_func
        plot_height = self.plot_height if plot_height_func is None else plot_height_func
        rp_by_scen = {}
        for scen in scen_list:
            b = built_by_scen[scen]
            prod = (b.get_column('NPV_build') / (b.get_column('pvprod_kW') * annuity) * 100).to_numpy()
            feed_df = b.filter(pl.col('netfeedin_kW') > 0)
            if feed_df.height < b.height:
                print(f'welfare_across_scen: {b.height - feed_df.height} houses of {scen} feed in 0 kWh, left out of the per-feed-in histogram.')
            feed = (feed_df.get_column('NPV_build') / (feed_df.get_column('netfeedin_kW') * annuity) * 100).to_numpy()
            rp_by_scen[scen] = (prod, feed)

        all_vals = np.concatenate([np.concatenate(v) for v in rp_by_scen.values()])
        # x_max = all_vals.max() if x_max_quantile is None else np.quantile(all_vals, x_max_quantile)     # replaced by x_range: the user picks the range
        # bins = np.linspace(min(all_vals.min(), 0.0), x_max, n_bins + 1)
        x_lo, x_hi = (min(all_vals.min(), 0.0), all_vals.max()) if x_range is None else x_range
        bins = np.linspace(x_lo, x_hi, n_bins + 1)
        stat_handles = [Line2D([], [], color='black', linestyle='--', linewidth=1.2, label='median'),
                        Line2D([], [], color='black', linestyle=':',  linewidth=1.5, label='mean')]
        fig, axes = plt.subplots(1, len(scen_list), figsize=(plot_width * len(scen_list), plot_height), sharex=True, sharey=True, squeeze=False)
        for ax, scen in zip(axes[0], scen_list):
            prod, feed = rp_by_scen[scen]
            # ax.hist(prod, bins=bins, color=tuple(c / 255 for c in prod_rgb),   alpha=hist_alpha, label=f'per kWh produced (median {np.median(prod):.1f})')    # replaced by the loop below (adds mean + median lines)
            # ax.hist(feed, bins=bins, color=tuple(c / 255 for c in feedin_rgb), alpha=hist_alpha, label=f'per kWh fed in (median {np.median(feed):.1f})')
            for vals, rgb, label in [(prod, prod_rgb, 'per kWh produced'), (feed, feedin_rgb, 'per kWh fed in')]:
                color = tuple(c / 255 for c in rgb)
                ax.hist(vals, bins=bins, color=color, alpha=hist_alpha, label=f'{label} (median {np.median(vals):.1f}, mean {vals.mean():.1f})')
                ax.axvline(np.median(vals), color=color, linestyle='--', linewidth=1.2)
                ax.axvline(vals.mean(),     color=color, linestyle=':',  linewidth=1.5)
            n_out_prod = int(((prod < x_lo) | (prod > x_hi)).sum())
            n_out_feed = int(((feed < x_lo) | (feed > x_hi)).sum())
            if n_out_prod + n_out_feed > 0:
                print(f'welfare_across_scen: {scen}: {n_out_prod} (produced) / {n_out_feed} (fed in) values outside x_range ({x_lo:.1f}, {x_hi:.1f}) Rp/kWh not shown in the histogram.')
                # ax.text(0.98, 0.55, f'not shown (> {x_max:.0f} Rp/kWh):\nproduced {n_out_prod}, fed in {n_out_feed}',     # dropped on request: no "not shown" note in the plot, console print only
                #         transform=ax.transAxes, ha='right', va='top', fontsize='x-small')
            ax.set_xlim(x_lo, x_hi)
            ax.set_title(f'{scen}{" (reference)" if scen == ref_scen else ""}\n{len(prod)} installations', fontsize='small')
            ax.set_xlabel(f'NPV per discounted lifetime kWh (Rp/kWh)\n(r = {r}, {T} years)', fontsize='small')
            hist_handles, _ = ax.get_legend_handles_labels()
            ax.legend(handles=hist_handles + stat_handles, fontsize='x-small', frameon=False,
                      title='Rp/kWh, all installations', title_fontsize='x-small')
        axes[0][0].set_ylabel('Frequency (n installations)')
        fig.tight_layout()
        self._save_figure(os.path.join(self.dir_path_export, f'{export_name}_npv_per_kwh_hist_{ref_scen}.png'),
                          plot_width * len(scen_list), plot_height)
        plt.close(fig)

        # 2) welfare table: timing effect valued with the reference NPV ----------
        if not examined_scen_list:
            print('welfare_across_scen: examined_scen_list is empty -> welfare table skipped (only the NPV per kWh histogram).')
            return None

        groups = ['built later', 'built earlier', 'same year', 'only in reference', 'only in scenario']
        ref_years = built_by_scen[ref_scen].select(['EGID', pl.col('build_year').alias('year_ref')])
        summary_rows = []
        for scen in examined_scen_list:
            scen_years = built_by_scen[scen].select(['EGID', pl.col('build_year').alias('year_scen')])
            comp = (
                # ref_years
                # .join(built_by_scen[scen].select(['EGID', pl.col('build_year').alias('year_scen')]), on='EGID', how='full', coalesce=True)     # replaced: how='full' needs polars >= 1.0, the HPC venv may run an older polars
                pl.concat([ref_years.select('EGID'), scen_years.select('EGID')]).unique()     # every house built in the reference or the scenario
                .join(ref_years,  on='EGID', how='left')
                .join(scen_years, on='EGID', how='left')
                .join(ref_value_df, on='EGID', how='left')
            )
            no_value = comp.filter(pl.col('V').is_null()).get_column('EGID').to_list()
            if no_value:
                raise ValueError(f'welfare_across_scen: {len(no_value)} houses built in {scen} have no NPV in the npv_df of {ref_scen}, e.g. {no_value[:5]}.')

            comp = comp.with_columns([
                pl.when(pl.col('year_ref').is_not_null())
                .then(pl.col('V') * pl.lit(1 + r).pow(-(pl.col('year_ref') - t0).cast(pl.Float64)))
                .otherwise(0.0).alias('W_ref'),
                pl.when(pl.col('year_scen').is_not_null())
                .then(pl.col('V') * pl.lit(1 + r).pow(-(pl.col('year_scen') - t0).cast(pl.Float64)))
                .otherwise(0.0).alias('W_scen'),
                (pl.col('year_scen') - pl.col('year_ref')).alias('shift_yr'),
            ]).with_columns([
                (pl.col('W_scen') - pl.col('W_ref')).alias('dW'),
                pl.when(pl.col('year_scen').is_null()).then(pl.lit('only in reference'))
                .when(pl.col('year_ref').is_null()).then(pl.lit('only in scenario'))
                .when(pl.col('shift_yr') > 0).then(pl.lit('built later'))
                .when(pl.col('shift_yr') < 0).then(pl.lit('built earlier'))
                .otherwise(pl.lit('same year')).alias('group'),
            ])

            for group in groups:
                g = comp.filter(pl.col('group') == group)
                summary_rows.append({
                    'scen': scen, 'group': group, 'n_houses': g.height,
                    'mean_shift_yr': g.get_column('shift_yr').mean() if g.height > 0 else None,
                    'dW_MCHF': g.get_column('dW').sum() / 1e6,
                    'dW_per_house_CHF': g.get_column('dW').sum() / g.height if g.height > 0 else None,
                    'W_ref_MCHF': None, 'W_scen_MCHF': None, 'dW_pct_of_W_ref': None,
                })
            W_ref, W_scen = comp.get_column('W_ref').sum(), comp.get_column('W_scen').sum()
            summary_rows.append({
                'scen': scen, 'group': 'total', 'n_houses': comp.height,
                'mean_shift_yr': comp.get_column('shift_yr').mean(),       # over houses built in both
                'dW_MCHF': (W_scen - W_ref) / 1e6,
                'dW_per_house_CHF': (W_scen - W_ref) / comp.height,
                'W_ref_MCHF': W_ref / 1e6, 'W_scen_MCHF': W_scen / 1e6, 'dW_pct_of_W_ref': (W_scen - W_ref) / W_ref * 100,
            })

        summary_df = pl.DataFrame(summary_rows, schema_overrides={c: pl.Float64 for c in ['mean_shift_yr', 'dW_MCHF', 'dW_per_house_CHF', 'W_ref_MCHF', 'W_scen_MCHF', 'dW_pct_of_W_ref']})
        summary_df.write_csv(os.path.join(self.dir_path_export, f'{export_name}_timing_table_{ref_scen}.csv'))

        # LaTeX tabular only (booktabs), one column group (n | shift | dW) per examined scenario
        def _fmt(val, d):
            return '--' if val is None else f'{val:,.{d}f}'.replace(',', "'")

        n_s = len(examined_scen_list)
        lines = [
            '\\begin{tabular}{l' + '|rrr' * n_s + '}',
            '  \\toprule',
            '  & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{s}}}'.replace('_', '\\_') for s in examined_scen_list) + ' \\\\',
            '  Group & ' + ' & '.join(['n & $\\Delta$ years & $\\Delta W$ (MCHF)'] * n_s) + ' \\\\',
            '  \\midrule',
        ]
        for group in groups + ['total']:
            if group == 'total':
                lines.append('  \\midrule')
            cells = []
            for scen in examined_scen_list:
                row = summary_df.filter((pl.col('scen') == scen) & (pl.col('group') == group)).row(0, named=True)
                cells += [_fmt(row['n_houses'], 0), _fmt(row['mean_shift_yr'], 1), _fmt(row['dW_MCHF'], 2)]
            lines.append(f'  {group[0].upper() + group[1:]} & ' + ' & '.join(cells) + ' \\\\')
        lines.append('  \\midrule')
        for label, col, d in [(f'$W$ reference (MCHF, {t0})', 'W_ref_MCHF', 2), (f'$W$ scenario (MCHF, {t0})', 'W_scen_MCHF', 2), ('$\\Delta W$ / $W$ reference (\\%)', 'dW_pct_of_W_ref', 2)]:
            cells = [f'\\multicolumn{{3}}{{r}}{{{_fmt(summary_df.filter((pl.col("scen") == s) & (pl.col("group") == "total")).row(0, named=True)[col], d)}}}'
                     for s in examined_scen_list]
            lines.append(f'  {label} & ' + ' & '.join(cells) + ' \\\\')
        lines += ['  \\bottomrule', '\\end{tabular}', '']

        txt_path = os.path.join(self.dir_path_export, f'{export_name}_timing_table_{ref_scen}.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        print(f'LaTeX file written: {txt_path}')

        return summary_df

import os
import sys
import json
import numpy as np
import polars as pl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.postanalysis.post_worstnode_worstweek import WorstNodes
from src.pvalloc.pvalloc_core import PVAllocCore


class CriticalNodesDetails(WorstNodes):
    """
    Details on the grid nodes that are critical, i.e. whose feed-in exceeds the node capacity
    (feedin_atnode_kW > kW_threshold, the same hours in which pvalloc books feedin_atnode_loss_kW > 0).

    Iterations: gridnode_df_<i>.parquet in zMC1/pred_gridprem_node_by_M is written at the START of
    iteration i (before that iteration's installations), so iteration i shows the grid state after
    the installations up to iteration i-1. Iteration i corresponds to n_iter == i in trange_prediction.parquet.

    Reuses the WorstNodes helpers (_resolve_iter_list, _load_gridnode_iter_df, _rgb_to_mpl, _save_figure)
    and the PostAnalysis attributes (data_path, dir_path_export, plot_width, plot_height, plot_dpi).
    """

    GKLAS_CLASSES = {'1110': 'single-family', '1121': 'double / row', '1122': 'multi-family'}


    # ---------------- helpers ----------------
    def _load_gridnode_iter_strict(self, scen, iter_val):
        """Like _load_gridnode_iter_df, but an explicitly requested iteration that was not exported raises
        instead of silently falling back to the final gridnode_df.parquet (which would show the wrong period)."""
        if iter_val is not None:
            iter_path = os.path.join(self.data_path, 'pvalloc', scen, 'zMC1', 'pred_gridprem_node_by_M', f'gridnode_df_{iter_val}.parquet')
            if not os.path.exists(iter_path):
                raise FileNotFoundError(f'No gridnode_df exported for iteration {iter_val} of {scen} ({iter_path}).')
        return self._load_gridnode_iter_df(scen, iter_val)

    def _iter_date_label(self, scen, iter_val):
        """'iter 12, 2035-12-31' for titles; date taken from zMC1/trange_prediction.parquet (n_iter == iter_val)."""
        if iter_val is None:
            return 'final state'
        path = os.path.join(self.data_path, 'pvalloc', scen, 'zMC1', 'trange_prediction.parquet')
        if os.path.exists(path):
            row = pl.read_parquet(path).filter(pl.col('n_iter') == int(iter_val))
            if row.height == 1:
                return f"iter {iter_val}, {row.get_column('date')[0].date()}"
        return f'iter {iter_val}'

    @staticmethod
    def _critical_hours_by_node(gridnode_df: pl.DataFrame):
        """Per node: n_critical (hours with feedin_atnode_kW > kW_threshold), n_noncritical = n_hours - n_critical,
        share_critical_pct. Sorted by n_critical (desc), ties by node name, so every plot uses the same ranking.
        Returns (crit_df, n_hours) with n_hours = number of distinct hours in the data (expected 8760)."""
        n_hours = gridnode_df.get_column('t_int').n_unique()
        if n_hours != 8760:
            print(f'critical_hours: data holds {n_hours} distinct hours, not 8760.')

        crit_df = (
            gridnode_df
            .group_by('grid_node')
            .agg([
                (pl.col('feedin_atnode_kW') > pl.col('kW_threshold')).sum().cast(pl.Int64).alias('n_critical'),
                pl.col('t_int').n_unique().alias('n_hours_node'),
                pl.len().alias('n_rows_node'),
            ])
        )
        incomplete = crit_df.filter((pl.col('n_hours_node') != n_hours) | (pl.col('n_rows_node') != pl.col('n_hours_node')))
        if incomplete.height > 0:
            print(f'critical_hours: {incomplete.height} nodes have missing or duplicate hours, e.g. {incomplete.head(3).to_dicts()}')

        crit_df = (
            crit_df
            .with_columns([
                (pl.lit(n_hours) - pl.col('n_critical')).alias('n_noncritical'),
                (pl.col('n_critical') / n_hours * 100).alias('share_critical_pct'),
            ])
            .drop(['n_hours_node', 'n_rows_node'])
            .sort(['n_critical', 'grid_node'], descending=[True, False])
        )
        return crit_df, n_hours

    @staticmethod
    def _to_float(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    def _node_characteristics(self, scen, eastwest_tag, south_tag) -> pl.DataFrame:
        """One row per grid node (all nodes with houses in topo_egid.json) with the house characteristics
        compared in critical_nodes_characteristics(). Shares in %, areas in m2 per house."""
        topo_path = os.path.join(self.data_path, 'pvalloc', scen, 'zMC1', 'topo_egid.json')
        with open(topo_path, 'r', encoding='utf-8') as f:
            topo = json.load(f)

        rows = []
        for egid, v in topo.items():
            gwr = v['gwr_info']
            rows.append({
                'EGID':      egid,
                'grid_node': str(v['grid_node']),
                'gklas':     str(gwr.get('gklas')),
                'garea':     self._to_float(gwr.get('garea')),
                'heatpump':  gwr.get('heating_system') == 'heatpump',
                'roof_area': float(sum((p.get('FLAECHE') or 0.0) for p in v['solkat_partitions'].values())),
            })
        egid_df = pl.DataFrame(rows, schema_overrides={'garea': pl.Float64})

        # roof orientation from the filter tags pvalloc uses (get_topo_filter_tag_mapping uses no instance state)
        tags = PVAllocCore.get_topo_filter_tag_mapping(self, topo)
        for tag in (eastwest_tag, south_tag):
            if tag not in tags.columns:
                raise ValueError(f'filter tag {tag!r} not produced by get_topo_filter_tag_mapping; available: {[c for c in tags.columns if c.startswith("filter_tag__")]}')
        egid_df = (
            egid_df
            .join(tags.select(['EGID', eastwest_tag, south_tag]), on='EGID', how='left')
            .with_columns([pl.col(eastwest_tag).fill_null(False), pl.col(south_tag).fill_null(False)])
            .with_columns([
                pl.col(eastwest_tag).alias('roof_eastwest'),
                (pl.col(south_tag) & ~pl.col(eastwest_tag)).alias('roof_south'),        # exclusive by construction, guard anyway
                (~pl.col(eastwest_tag) & ~pl.col(south_tag)).alias('roof_other'),
            ])
        )

        def share(expr, name):
            return (expr.cast(pl.Float64).mean() * 100).alias(name)

        node_df = (
            egid_df
            .group_by('grid_node')
            .agg([
                pl.len().alias('n_houses'),
                share(pl.col('gklas') == '1110', 'share_SFH_pct'),
                share(pl.col('gklas') == '1121', 'share_double_pct'),
                share(pl.col('gklas') == '1122', 'share_MFH_pct'),
                share(~pl.col('gklas').is_in(list(self.GKLAS_CLASSES.keys())), 'share_other_gklas_pct'),
                pl.col('garea').mean().alias('avg_garea_m2'),
                share(pl.col('heatpump'), 'share_heatpump_pct'),
                pl.col('roof_area').mean().alias('avg_roof_area_m2'),
                share(pl.col('roof_eastwest'), 'share_eastwest_pct'),
                share(pl.col('roof_south'), 'share_south_pct'),
                share(pl.col('roof_other'), 'share_other_roof_pct'),
            ])
            .sort('grid_node')
        )
        return node_df


    # ---------------- 1) critical vs non-critical hours per node ----------------
    def critical_hours_bars(self,
                            scen,
                            iter_list: list = None,
                            n_nodes: int = 20,
                            gridnode_list: list = None,
                            title = 'Critical vs. Non-critical Hours per Node',
                            export_name = 'critical_hours_bars',
                            x_label = 'Hours of the year',
                            critical_rgb = (214, 39, 40),
                            noncritical_rgb = (200, 200, 200),
                            show_bar_labels = True,
                            vertical_bars: bool = False,
                            plot_width_func = None,
                            plot_height_func = None,) -> dict:
        """
        Horizontal stacked bars, one per node: critical hours (feed-in > node capacity) from 0, non-critical
        hours stacked after it, so every bar has the same total length (all hours of the year, 8760).
        vertical_bars: False = lying bars, most critical node on top; True = upright bars, most critical node on the right.
        Nodes: the n_nodes with the most critical hours, or gridnode_list (kept in ranking order).
        iter_list: iterations to plot, one figure each (None = latest exported iteration).
        Returns {iter_val: [nodes in plot with >= 1 critical hour]} (iter_val None = final gridnode_df), e.g. to pass to
        critical_nodes_characteristics(). Nodes with 0 critical hours are plotted (if fewer than n_nodes are critical, the
        rest are filled with 0-hour nodes in name order) but not returned, because they are not critical.
        """
        iter_vals = list(iter_list) if iter_list is not None else self._resolve_iter_list(scen, None)
        critical_color, noncritical_color = self._rgb_to_mpl(critical_rgb), self._rgb_to_mpl(noncritical_rgb)
        nodes_by_iter = {}

        for iter_val in iter_vals:
            gridnode_df, iter_label = self._load_gridnode_iter_strict(scen, iter_val)
            crit_df, n_hours = self._critical_hours_by_node(gridnode_df)
            del gridnode_df

            if gridnode_list is not None:
                wanted = [str(n) for n in gridnode_list]
                missing = [n for n in wanted if n not in crit_df.get_column('grid_node').to_list()]
                if missing:
                    raise ValueError(f'critical_hours_bars: nodes {missing} not in gridnode_df of {scen} (iter {iter_label}).')
                sel_df = crit_df.filter(pl.col('grid_node').is_in(wanted))
            else:
                sel_df = crit_df.head(n_nodes)

            nodes    = sel_df.get_column('grid_node').to_list()
            critical = sel_df.get_column('n_critical').to_numpy()
            noncrit  = sel_df.get_column('n_noncritical').to_numpy()

            if not vertical_bars:
                y = np.arange(len(nodes))

                plot_width  = self.plot_width if plot_width_func is None else plot_width_func
                plot_height = max(self.plot_height, 0.28 * len(nodes) + 1.8) if plot_height_func is None else plot_height_func
                fig, ax = plt.subplots(figsize=(plot_width, plot_height))

                ax.barh(y, critical, color=critical_color, label='critical hours (feed-in > node capacity)')
                ax.barh(y, noncrit, left=critical, color=noncritical_color, label='non-critical hours')
                if show_bar_labels:
                    for yi, c in zip(y, critical):
                        ax.text(c + 0.01 * n_hours, yi, f'{int(c)} h ({c / n_hours:.1%})', va='center', ha='left', fontsize='x-small')

                ax.set_yticks(y)
                ax.set_yticklabels([f'node {n}' for n in nodes], fontsize='small')
                ax.invert_yaxis()                                   # most critical node on top
                ax.set_xlim(0, n_hours)
                ax.set_xticks(np.linspace(0, n_hours, 5))
                ax.set_xticklabels([f'{int(t)}' for t in np.linspace(0, n_hours, 5)])
                ax.set_xlabel(x_label)
                ax.set_title(f'{title}\n{scen} ({self._iter_date_label(scen, iter_val)})', fontsize='medium')
                ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.07 - 0.6 / plot_height), ncol=2, frameon=False, fontsize='x-small')
                fig.tight_layout()

            else:
                x = np.arange(len(nodes))[::-1]                     # most critical node on the right

                plot_width  = max(self.plot_width, 0.35 * len(nodes) + 1.5) if plot_width_func is None else plot_width_func
                plot_height = self.plot_height if plot_height_func is None else plot_height_func
                fig, ax = plt.subplots(figsize=(plot_width, plot_height))

                ax.bar(x, critical, color=critical_color, label='critical hours (feed-in > node capacity)')
                ax.bar(x, noncrit, bottom=critical, color=noncritical_color, label='non-critical hours')
                if show_bar_labels:
                    for xi, c in zip(x, critical):
                        ax.text(xi, c + 0.01 * n_hours, f'{int(c)} h ({c / n_hours:.1%})', va='bottom', ha='center', rotation=90, fontsize='x-small')

                ax.set_xticks(x)
                ax.set_xticklabels([f'node {n}' for n in nodes], rotation=90, fontsize='small')
                ax.set_ylim(0, n_hours)
                ax.set_yticks(np.linspace(0, n_hours, 5))
                ax.set_yticklabels([f'{int(t)}' for t in np.linspace(0, n_hours, 5)])
                ax.set_ylabel(x_label)
                ax.set_title(f'{title}\n{scen} ({self._iter_date_label(scen, iter_val)})', fontsize='medium')
                fig.legend(loc='lower center', ncol=2, frameon=False, fontsize='x-small')     # below the rotated node names
                fig.tight_layout(rect=[0, 0.3 / plot_height, 1, 1])

            self._save_figure(os.path.join(self.dir_path_export, f'{export_name}_{scen}_iter{iter_label}.png'), plot_width, plot_height)
            plt.close(fig)
            nodes_by_iter[iter_val] = sel_df.filter(pl.col('n_critical') > 0).get_column('grid_node').to_list()

        return nodes_by_iter


    # ---------------- 2) characteristics of critical nodes vs. all nodes ----------------
    def critical_nodes_characteristics(self,
                                       scen,
                                       iter_val: int = None,
                                       n_nodes: int = 20,
                                       critical_nodes: list = None,
                                       eastwest_tag = 'filter_tag__eastwest_70pr',
                                       south_tag = 'filter_tag__south_50pr',
                                       title = 'Critical Nodes vs. All Nodes',
                                       export_name = 'critical_nodes_characteristics',
                                       critical_rgb = (214, 39, 40),
                                       sample_rgb = (110, 110, 110),
                                       jitter = 0.18,
                                       random_seed = 0,
                                       plot_width_func = None,
                                       plot_height_func = None,) -> pl.DataFrame:
        """
        Compares the house characteristics of the critical nodes with all nodes of the sample (all nodes with houses
        in topo_egid.json). One panel per characteristic: boxplot + jittered dots of all nodes (distribution),
        black diamond = mean of all nodes, red dots = critical nodes, red diamond = mean of the critical nodes.
        Critical nodes: critical_nodes if given (e.g. from critical_hours_bars), else the n_nodes with the most
        critical hours in iteration iter_val (None = latest exported iteration), same ranking as critical_hours_bars.
        Also exports the node-level table (csv) behind the figure and returns it.
        """
        if iter_val is None:
            iter_val = self._resolve_iter_list(scen, None)[0]
        gridnode_df, iter_label = self._load_gridnode_iter_strict(scen, iter_val)
        crit_df, _ = self._critical_hours_by_node(gridnode_df)
        del gridnode_df

        critical_nodes = crit_df.head(n_nodes).get_column('grid_node').to_list() if critical_nodes is None else [str(n) for n in critical_nodes]

        # only nodes with >= 1 critical hour count as critical (top n_nodes is filled with 0-hour nodes if fewer are critical)
        n_critical_by_node = dict(zip(crit_df.get_column('grid_node').to_list(), crit_df.get_column('n_critical').to_list()))
        not_critical = [n for n in critical_nodes if n_critical_by_node.get(n, 0) == 0]
        if not_critical:
            print(f'critical_nodes_characteristics: dropped {len(not_critical)} nodes without critical hours in iter {iter_label}: {not_critical[:10]}')
        critical_nodes = [n for n in critical_nodes if n_critical_by_node.get(n, 0) > 0]
        if not critical_nodes:
            raise ValueError(f'critical_nodes_characteristics: no selected node has a critical hour in {scen} (iter {iter_label}), nothing to compare.')

        node_df = self._node_characteristics(scen, eastwest_tag, south_tag)
        missing = [n for n in critical_nodes if n not in node_df.get_column('grid_node').to_list()]
        if missing:
            raise ValueError(f'critical_nodes_characteristics: nodes {missing} have no houses in topo_egid.json of {scen}.')
        node_df = (
            node_df
            .join(crit_df.select(['grid_node', 'n_critical', 'share_critical_pct']), on='grid_node', how='left')
            .with_columns(pl.col('grid_node').is_in(critical_nodes).alias('is_critical'))
        )

        house_type_metrics = [('share_SFH_pct', 'single'), ('share_double_pct', 'double / row'), ('share_MFH_pct', 'multi')]
        if node_df.get_column('share_other_gklas_pct').max() > 0:
            house_type_metrics.append(('share_other_gklas_pct', 'other'))
        panels = [
            # (panel title, [(column, x label)], y label, is_share)
            ('Houses per node',                 [('n_houses', 'houses')],                       'number of houses',                 False),
            ('House type (GKLAS)',              house_type_metrics,                             'share of houses in node (%)',      True),
            ('Building area per house',         [('avg_garea_m2', 'GAREA')],                    'avg. building area GAREA (m²)',    False),
            ('Heat pumps',                      [('share_heatpump_pct', 'heat pump')],          'share of houses in node (%)',      True),
            ('Roof area per house',             [('avg_roof_area_m2', 'roof area')],            'avg. roof area per house (m²)',    False),
            ('Roof orientation (filter tags)',  [('share_eastwest_pct', 'east-west'),
                                                 ('share_south_pct', 'south'),
                                                 ('share_other_roof_pct', 'other')],            'share of houses in node (%)',      True),
        ]

        critical_color, sample_color = self._rgb_to_mpl(critical_rgb), self._rgb_to_mpl(sample_rgb)
        box_face = (*sample_color, 0.12)
        rng = np.random.default_rng(random_seed)
        is_crit = pl.col('is_critical')

        plot_width  = self.plot_width  if plot_width_func  is None else plot_width_func
        plot_height = self.plot_height if plot_height_func is None else plot_height_func
        fig, axes = plt.subplots(2, 3, figsize=(plot_width * 3, plot_height * 2))

        for ax, (panel_title, metrics, y_label, is_share) in zip(axes.flat, panels):
            tick_labels = []
            for xi, (col, x_lab) in enumerate(metrics):
                all_vals  = node_df.get_column(col).drop_nulls().to_numpy()
                crit_vals = node_df.filter(is_crit).get_column(col).drop_nulls().to_numpy()

                ax.boxplot(all_vals, positions=[xi], widths=0.5, showfliers=False, patch_artist=True,
                           boxprops=dict(facecolor=box_face, edgecolor=sample_color), medianprops=dict(color=sample_color),
                           whiskerprops=dict(color=sample_color), capprops=dict(color=sample_color), zorder=1)
                ax.scatter(xi + rng.uniform(-jitter, jitter, all_vals.size), all_vals,
                           s=6, color=sample_color, alpha=0.3, linewidths=0, zorder=2)
                ax.scatter(xi + rng.uniform(-jitter, jitter, crit_vals.size), crit_vals,
                           s=20, color=critical_color, alpha=0.85, edgecolors='white', linewidths=0.4, zorder=3)
                ax.scatter([xi - 0.34], [all_vals.mean()], marker='D', s=36, color='black', zorder=4)
                ax.scatter([xi + 0.34], [crit_vals.mean()], marker='D', s=36, color=critical_color, edgecolors='black', zorder=4)
                tick_labels.append(f'{x_lab}\nall: {all_vals.mean():.1f}\ncrit.: {crit_vals.mean():.1f}')

            ax.set_xticks(range(len(metrics)))
            ax.set_xticklabels(tick_labels, fontsize='x-small')
            ax.set_xlim(-0.6, len(metrics) - 0.4)
            if is_share:
                ax.set_ylim(-3, 103)
            ax.set_ylabel(y_label, fontsize='small')
            ax.set_title(panel_title, fontsize='medium')
            ax.tick_params(axis='y', labelsize='x-small')

        n_all, n_crit = node_df.height, len(critical_nodes)
        legend_handles = [
            Patch(facecolor=box_face, edgecolor=sample_color, label='all nodes: box = interquartile range, line = median, whiskers = 1.5 IQR'),
            Line2D([], [], marker='o', ls='', markersize=4, color=sample_color, alpha=0.5, label=f'single node, all nodes (n = {n_all})'),
            Line2D([], [], marker='o', ls='', markersize=5, color=critical_color, label=f'critical node (top {n_crit} by critical hours)'),
            Line2D([], [], marker='D', ls='', markersize=6, color='black', label='mean of all nodes'),
            Line2D([], [], marker='D', ls='', markersize=6, color=critical_color, markeredgecolor='black', label='mean of critical nodes'),
        ]
        fig.legend(handles=legend_handles, loc='lower center', ncol=3, frameon=False, fontsize='small')
        fig.suptitle(f'{title}\n{scen} ({self._iter_date_label(scen, iter_val)}), roof tags: {eastwest_tag} / {south_tag}', fontsize='large')
        fig.tight_layout(rect=[0, 0.07, 1, 0.98])

        self._save_figure(os.path.join(self.dir_path_export, f'{export_name}_{scen}_iter{iter_label}.png'), plot_width * 3, plot_height * 2)
        plt.close(fig)

        node_df.sort(['is_critical', 'n_critical'], descending=[True, True]).write_csv(
            os.path.join(self.dir_path_export, f'{export_name}_{scen}_iter{iter_label}.csv'))
        return node_df

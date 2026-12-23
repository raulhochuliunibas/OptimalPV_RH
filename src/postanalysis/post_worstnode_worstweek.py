import os
import glob
import json
import numpy as np
import polars as pl
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.transforms import offset_copy


class _PlotExportMixin:
    """
    Shared save/export helpers used by every postanalysis topic class in this file.
    """
    def _write_latex_from_template(self,
                                template_file,
                                export_file,
                                replacements):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        template_path = template_file if os.path.isabs(template_file) else os.path.join(script_dir, template_file)
        export_path = export_file if os.path.isabs(export_file) else os.path.join(self.dir_path_export, export_file)

        with open(template_path, 'r', encoding='utf-8') as f:
            template_text = f.read()

        filled_text = template_text.format(**replacements)

        with open(export_path, 'w', encoding='utf-8') as f:
            f.write(filled_text)

        print(f'LaTeX file written: {export_path}')

    def _save_figure(self, export_path, plot_width=None, plot_height=None):
        fig = plt.gcf()
        if plot_width is not None and plot_height is not None:
            fig.set_size_inches(plot_width, plot_height, forward=True)
        plt.savefig(export_path, dpi=self.plot_dpi)


class WorstNodes(_PlotExportMixin):
    """
    Class to analyze and visualize the worst nodes in terms of excess feed-in over time and specific nodes.
    """
    def _rgb_to_mpl(self, rgb):
        return tuple(c / 255.0 if max(rgb) > 1.0 else c for c in rgb)

    def _resolve_iter_list(self, scen, iter_list):
        if iter_list is not None:
            return list(iter_list)

        iter_dir = os.path.join(self.data_path, 'pvalloc', scen, 'zMC1', 'pred_gridprem_node_by_M')
        iter_nums = []
        for f in glob.glob(os.path.join(iter_dir, 'gridnode_df_*.parquet')):
            suffix = os.path.splitext(os.path.basename(f))[0].rsplit('_', 1)[-1]
            if suffix.isdigit():
                iter_nums.append(int(suffix))

        return [max(iter_nums)] if iter_nums else [None]

    def _load_gridnode_iter_df(self, scen, iter_val):
        if iter_val is not None:
            iter_path = os.path.join(
                self.data_path, 'pvalloc', scen, 'zMC1', 'pred_gridprem_node_by_M', f'gridnode_df_{iter_val}.parquet'
            )
            if os.path.exists(iter_path):
                return pl.read_parquet(iter_path), str(iter_val)

        final_path = os.path.join(self.data_path, 'pvalloc', scen, 'zMC1', 'gridnode_df.parquet')
        return pl.read_parquet(final_path), ('final' if iter_val is None else str(iter_val))

    def _topo_egid_counts(self, scen):
        topo = json.load(open(os.path.join(self.data_path, 'pvalloc', scen, 'zMC1', 'topo_egid.json'), 'r'))
        topo_rows = [{'EGID': k, 'grid_node': v['grid_node']} for k, v in topo.items()]
        return pl.DataFrame(topo_rows).group_by('grid_node').agg(pl.len().alias('n_egid'))

    def _build_threshold_segments(self, x_vals, y_vals, threshold):
        below_segments = []
        above_segments = []

        for idx in range(len(x_vals) - 1):
            x0, x1 = float(x_vals[idx]), float(x_vals[idx + 1])
            y0, y1 = float(y_vals[idx]), float(y_vals[idx + 1])

            if y0 <= threshold and y1 <= threshold:
                below_segments.append([(x0, y0), (x1, y1)])
                continue
            if y0 >= threshold and y1 >= threshold:
                above_segments.append([(x0, y0), (x1, y1)])
                continue

            x_cross = x0 if y1 == y0 else x0 + (threshold - y0) * (x1 - x0) / (y1 - y0)
            crossing_point = (x_cross, threshold)
            if y0 < threshold < y1:
                below_segments.append([(x0, y0), crossing_point])
                above_segments.append([crossing_point, (x1, y1)])
            else:
                above_segments.append([(x0, y0), crossing_point])
                below_segments.append([crossing_point, (x1, y1)])

        return below_segments, above_segments



    def excessfeedin_annualTS(self,
                            scen,
                            title = 'Excess Feed-in - Annual Time Series',
                            export_name = 'excessfeedin_annualTS',
                            gridnode_list: list = None,
                            n_worstnodes: int = None,
                            iter_list: list = None,
                            x_label = 'Hour of year',
                            y_label = 'Feed-in at node (kW)',
                            y_scaling = 1.0,
                            linewidth = 0.6,
                            excess_rgb_line = (214, 39, 40),
                            production_rgb_line = (31, 119, 180),
                            legend_loc = 'upper left',
                            plot_width_func = None,
                            plot_height_func = None,):

        iter_vals = self._resolve_iter_list(scen, iter_list)

        for iter_val in iter_vals:
            gridnode_df, iter_label = self._load_gridnode_iter_df(scen, iter_val)

            if gridnode_list is not None:
                nodes_to_plot = list(gridnode_list)
            elif n_worstnodes is not None:
                nodes_to_plot = (
                    gridnode_df
                    .group_by('grid_node')
                    .agg(pl.col('feedin_atnode_loss_kW').sum().alias('total_loss_kW'))
                    .sort('total_loss_kW', descending=True)
                    .head(n_worstnodes)
                    .get_column('grid_node')
                    .to_list()
                )
            else:
                nodes_to_plot = gridnode_df.get_column('grid_node').unique().to_list()

            below_segments_all = []
            above_segments_all = []
            y_min_global, y_max_global = 0.0, 0.0

            for node in nodes_to_plot:
                node_df = gridnode_df.filter(pl.col('grid_node') == node).sort('t_int')
                if node_df.is_empty():
                    continue

                threshold_value = float(node_df.get_column('kW_threshold')[0]) * y_scaling
                x_values = node_df.get_column('t_int').to_numpy()
                y_values = (node_df.get_column('feedin_atnode_kW') * y_scaling).to_numpy()

                below_segments, above_segments = self._build_threshold_segments(x_values, y_values, threshold_value)
                below_segments_all.extend(below_segments)
                above_segments_all.extend(above_segments)

                y_min_global = min(y_min_global, float(y_values.min()))
                y_max_global = max(y_max_global, float(y_values.max()))

            plot_width = self.plot_width if plot_width_func is None else plot_width_func
            plot_height = self.plot_height if plot_height_func is None else plot_height_func
            plt.figure(figsize=(plot_width, plot_height))
            ax = plt.gca()

            if below_segments_all:
                ax.add_collection(LineCollection(
                    below_segments_all,
                    colors=[self._rgb_to_mpl(production_rgb_line)],
                    linewidths=linewidth,
                    label='accommodated feed-in',
                ))
            if above_segments_all:
                ax.add_collection(LineCollection(
                    above_segments_all,
                    colors=[self._rgb_to_mpl(excess_rgb_line)],
                    linewidths=linewidth,
                    label='excess feed-in',
                ))

            ax.set_xlim(1, 8760)
            y_pad = max(1.0, 0.05 * (y_max_global - y_min_global if y_max_global > y_min_global else 1.0))
            ax.set_ylim(y_min_global - y_pad, y_max_global + y_pad)

            plt.xlabel(x_label)
            plt.ylabel(y_label)
            plt.title(f'{title} (iter {iter_label})')
            plt.legend(loc=legend_loc)
            plt.tight_layout()
            self._save_figure(
                os.path.join(self.dir_path_export, f'{export_name}_{scen}_iter{iter_label}.png'),
                plot_width,
                plot_height,
            )
            plt.close()

    def excessfeedin_worstnodes_bars(self,
                                    scen,
                                    iter_list: list = None,
                                    n_bars: int | None = None,
                                    export_name = 'excessfeedin_worstnodes_bars',
                                    title = 'Nodes with the Most Excess Feed-in',
                                    bar_rgb = (214, 39, 40),
                                    n_highlight: int = 5,
                                    highlight_rgb_list = ((31, 119, 180), (255, 127, 14), (44, 160, 44), (148, 103, 189), (140, 86, 75)),
                                    plot_size_func = None,
                                    plot_width_func = None,
                                    plot_height_func = None,):

        iter_vals = self._resolve_iter_list(scen, iter_list)
        topo_counts = self._topo_egid_counts(scen)

        for iter_val in iter_vals:
            gridnode_df, iter_label = self._load_gridnode_iter_df(scen, iter_val)

            node_totals = (
                gridnode_df
                .group_by('grid_node')
                .agg([
                    pl.col('feedin_atnode_loss_kW').sum().alias('total_loss_kW'),
                    pl.col('feedin_atnode_kW').sum().alias('total_production_kW'),
                ])
                .join(topo_counts, on='grid_node', how='left')
                .with_columns([
                    # (pl.col('total_loss_kW') / pl.col('total_production_kW')).alias('loss_per_production'),   # replaced: nodes without feed-in gave 0/0 = NaN, which polars sorts above every number (top of the panel in early iterations)
                    pl.when(pl.col('total_production_kW') > 0)
                    .then(pl.col('total_loss_kW') / pl.col('total_production_kW'))
                    .otherwise(0.0)
                    .alias('loss_per_production'),
                    (pl.col('total_loss_kW') / pl.col('n_egid')).alias('loss_per_house'),
                ])
            )

            bar_specs = [
                ('total_loss_kW', 'Total excess feed-in (kWh)'),
                ('loss_per_production', 'Excess / production (share)'),
                ('loss_per_house', 'Excess per house (kWh)'),
            ]

            # any node that ranks in the top n_highlight of *any* panel gets a
            # unique, persistent color so it can be spotted across all three
            # panels, regardless of which metric each one is sorted by
            top_nodes = []
            for col, _ in bar_specs:
                for node in (
                    node_totals.sort(col, descending=True)
                    .head(n_highlight)
                    .get_column('grid_node')
                    .to_list()
                ):
                    if node not in top_nodes:
                        top_nodes.append(node)

            highlight_colors = list(highlight_rgb_list)
            if len(top_nodes) > len(highlight_colors):
                highlight_colors += sns.color_palette('husl', n_colors=len(top_nodes) - len(highlight_colors))

            default_color = self._rgb_to_mpl(bar_rgb)
            node_color_map = {
                node: self._rgb_to_mpl(rgb)
                for node, rgb in zip(top_nodes, highlight_colors)
            }

            plot_width = self.plot_width if plot_width_func is None else plot_width_func
            plot_height = self.plot_height if plot_height_func is None else plot_height_func
            fig, axes = plt.subplots(1, 3, figsize=(plot_width * 3, plot_height))

            for ax, (col, sub_label) in zip(axes, bar_specs):
                top_df = node_totals.sort(col, descending=True)
                if n_bars is not None:
                    top_df = top_df.head(n_bars)
                nodes_in_plot = top_df.get_column('grid_node').to_list()
                node_labels = [str(v) for v in nodes_in_plot]
                values = top_df.get_column(col).to_list()
                bar_colors = [node_color_map.get(node, default_color) for node in nodes_in_plot]
                ax.barh(node_labels, values, color=bar_colors)
                ax.invert_yaxis()
                ax.set_xlabel(sub_label)
                ax.set_title(sub_label)

            if node_color_map:
                legend_handles = [
                    Patch(facecolor=node_color_map[node], label=f'node {node}')
                    for node in top_nodes
                ]
                fig.legend(
                    handles=legend_handles,
                    loc='upper center',
                    bbox_to_anchor=(0.5, 0.92),
                    ncol=min(len(legend_handles), 5),
                    frameon=False,
                    fontsize=9,
                    title=f'Nodes in the top {n_highlight} of any panel',
                )

            fig.suptitle(f'{title} (iter {iter_label})', y=0.99)
            plt.tight_layout(rect=[0, 0, 1, 0.82])
            self._save_figure(
                os.path.join(self.dir_path_export, f'{export_name}_{scen}_iter{iter_label}.png'),
                plot_width * 3,
                plot_height,
            )
            plt.close()

        return top_nodes

    def excessfeedin_worstnodes_bars_joint(self,
                                          scen,
                                          iter_list: list,
                                          n_bars: int = 20,
                                          transpose_plot_layout: bool = False,
                                          share_value_axis: bool = True,
                                          export_name = 'excessfeedin_worstnodes_bars_joint',
                                          title = 'Nodes with the Most Excess Feed-in across Iterations',
                                          bar_rgb = (190, 190, 190),
                                          n_highlight: int = 5,
                                          highlight_rgb_list = ((31, 119, 180), (255, 127, 14), (44, 160, 44), (148, 103, 189), (140, 86, 75)),
                                          marker_rgb = (0, 0, 0),
                                          plot_width_func = None,
                                          plot_height_func = None,):
        """
        All iterations of iter_list in one figure, 3 measures (total excess, excess / feed-in, excess per house).
        The highest iteration is the main iteration: per measure it selects the n_bars nodes with the most excess
        and fixes their order; every lower iteration shows the same nodes in the same order.
        transpose_plot_layout False: upright bars, worst node on the right, iterations as rows (main iteration on top).
        transpose_plot_layout True:  lying bars, worst node on top, iterations as columns (main iteration on the left).
        share_value_axis: all iterations of one measure use the same value scale.
        Colours: nodes in the top n_highlight of any measure in the main iteration, same colour in every iteration.
        Black triangle: node is in the top n_highlight of that panel's own iteration and measure (ranked over all nodes).
        plot_width_func / plot_height_func: size of ONE panel. Returns the coloured nodes.
        """
        iter_vals = sorted(set(int(i) for i in iter_list), reverse=True)        # main (highest) iteration first
        if not iter_vals:
            raise ValueError('excessfeedin_worstnodes_bars_joint: iter_list is empty.')
        main_iter = iter_vals[0]
        topo_counts = self._topo_egid_counts(scen)

        bar_specs = [
            ('total_loss_kW',       'Total excess feed-in (kWh)'),
            ('loss_per_production', 'Excess / feed-in (share)'),
            ('loss_per_house',      'Excess per house (kWh)'),
        ]

        # per-node totals of every iteration ----------
        totals_by_iter = {}
        for iter_val in iter_vals:
            iter_path = os.path.join(self.data_path, 'pvalloc', scen, 'zMC1', 'pred_gridprem_node_by_M', f'gridnode_df_{iter_val}.parquet')
            if not os.path.exists(iter_path):
                raise FileNotFoundError(f'No gridnode_df exported for iteration {iter_val} of {scen} ({iter_path}).')
            gridnode_df, _ = self._load_gridnode_iter_df(scen, iter_val)
            node_totals = (
                gridnode_df
                .group_by('grid_node')
                .agg([
                    pl.col('feedin_atnode_loss_kW').sum().alias('total_loss_kW'),
                    pl.col('feedin_atnode_kW').sum().alias('total_production_kW'),
                ])
                .join(topo_counts, on='grid_node', how='left')
                .with_columns([
                    # no feed-in -> no excess -> share 0 (0/0 would be NaN, which polars sorts above every number)
                    pl.when(pl.col('total_production_kW') > 0)
                    .then(pl.col('total_loss_kW') / pl.col('total_production_kW'))
                    .otherwise(0.0)
                    .alias('loss_per_production'),
                    (pl.col('total_loss_kW') / pl.col('n_egid')).alias('loss_per_house'),
                ])
            )
            del gridnode_df
            no_houses = node_totals.filter(pl.col('n_egid').is_null()).get_column('grid_node').to_list()
            if no_houses:
                raise ValueError(f'excessfeedin_worstnodes_bars_joint: nodes {no_houses[:10]} of iter {iter_val} have no houses in topo_egid.json of {scen}.')
            totals_by_iter[iter_val] = node_totals

        # node selection + order per measure, from the main iteration ----------
        main_df = totals_by_iter[main_iter]
        sel_nodes_by_col = {}
        top_nodes = []
        for col, _ in bar_specs:
            ranked_nodes = main_df.sort([col, 'grid_node'], descending=[True, False]).get_column('grid_node').to_list()
            sel_nodes_by_col[col] = ranked_nodes[:n_bars]
            for node in ranked_nodes[:n_highlight]:
                if node not in top_nodes:
                    top_nodes.append(node)

        highlight_colors = list(highlight_rgb_list)
        if len(top_nodes) > len(highlight_colors):
            highlight_colors += sns.color_palette('husl', n_colors=len(top_nodes) - len(highlight_colors))
        default_color = self._rgb_to_mpl(bar_rgb)
        marker_color = self._rgb_to_mpl(marker_rgb)
        node_color_map = {node: self._rgb_to_mpl(rgb) for node, rgb in zip(top_nodes, highlight_colors)}

        # figure: rows = iterations, columns = measures (transposed: rows = measures, columns = iterations) ----------
        plot_width  = self.plot_width  if plot_width_func  is None else plot_width_func
        plot_height = self.plot_height if plot_height_func is None else plot_height_func
        if not transpose_plot_layout:
            n_rows, n_cols = len(iter_vals), len(bar_specs)
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(plot_width * n_cols, plot_height * n_rows), squeeze=False,
                                     sharex='col', sharey='col' if share_value_axis else False)
        else:
            n_rows, n_cols = len(bar_specs), len(iter_vals)
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(plot_width * n_cols, plot_height * n_rows), squeeze=False,
                                     sharey='row', sharex='row' if share_value_axis else False)

        for i_it, iter_val in enumerate(iter_vals):
            df = totals_by_iter[iter_val]
            value_df = dict(zip(df.get_column('grid_node').to_list(), df.select([c for c, _ in bar_specs]).to_dicts()))

            for i_m, (col, sub_label) in enumerate(bar_specs):
                ax = axes[i_it, i_m] if not transpose_plot_layout else axes[i_m, i_it]
                nodes = sel_nodes_by_col[col]
                missing = [n for n in nodes if n not in value_df]
                if missing:
                    raise ValueError(f'excessfeedin_worstnodes_bars_joint: nodes {missing} of iter {main_iter} not in gridnode_df of iter {iter_val} ({scen}).')
                values = [value_df[n][col] for n in nodes]
                colors = [node_color_map.get(n, default_color) for n in nodes]

                # own top n_highlight of this iteration + measure, ranked over all nodes
                own_top = df.sort([col, 'grid_node'], descending=[True, False]).head(n_highlight).get_column('grid_node').to_list()
                own_top_idx = [k for k, n in enumerate(nodes) if n in own_top]

                if not transpose_plot_layout:
                    pos = np.arange(len(nodes))[::-1]                   # worst node of the main iteration on the right
                    ax.bar(pos, values, color=colors)
                    ax.plot(pos[own_top_idx], [values[k] for k in own_top_idx], linestyle='none', marker='v', markersize=4,
                            color=marker_color, clip_on=False, transform=offset_copy(ax.transData, fig=fig, y=4, units='points'))
                    ax.set_xticks(pos)
                    ax.set_xticklabels(nodes, rotation=90, fontsize='x-small')
                    ax.margins(y=0.1)                                   # headroom for the triangles above the tallest bar
                else:
                    pos = np.arange(len(nodes))                         # worst node of the main iteration on top (after invert)
                    ax.barh(pos, values, color=colors)
                    ax.plot([values[k] for k in own_top_idx], pos[own_top_idx], linestyle='none', marker='<', markersize=4,
                            color=marker_color, clip_on=False, transform=offset_copy(ax.transData, fig=fig, x=4, units='points'))
                    ax.set_yticks(pos)
                    ax.set_yticklabels(nodes, fontsize='x-small')
                    if i_it == 0:
                        ax.invert_yaxis()                               # shared y axis per row: invert once
                    ax.margins(x=0.1)                                   # headroom for the triangles right of the longest bar

                if iter_val == main_iter:
                    ax.set_title(f'iter {iter_val} (ranking): {sub_label}', fontsize='small')
                else:
                    # note in the title, so it never overlaps a bar
                    n_not_shown = len([n for n in own_top if n not in nodes])
                    ax.set_title(f'iter {iter_val}: {sub_label}\n{n_not_shown} of iter {iter_val} top {n_highlight} not shown', fontsize='small')
                ax.tick_params(axis='both', labelsize='x-small')

        legend_handles = [Patch(facecolor=node_color_map[n], label=f'node {n}') for n in top_nodes]
        legend_handles.append(Line2D([], [], linestyle='none', marker='v' if not transpose_plot_layout else '<', markersize=5,
                                     color=marker_color, label=f'top {n_highlight} of that iteration'))
        fig.legend(
            handles=legend_handles,
            loc='lower center',
            bbox_to_anchor=(0.5, 0.0),
            ncol=min(len(legend_handles), 8),
            frameon=False,
            fontsize='small',
            title=f'Coloured: top {n_highlight} of any measure in iter {main_iter}',
            title_fontsize='small',
        )
        fig_height = plot_height * n_rows
        # suptitle 0.1 inch below the top edge (default y=0.98 is a share of the height and overlaps the panel titles in tall figures)
        fig.suptitle(f'{title}\n{scen}, nodes selected and ordered by iter {main_iter}', fontsize='medium', y=1 - 0.1 / fig_height)
        legend_rows = int(np.ceil(len(legend_handles) / 8))
        plt.tight_layout(rect=[0, (0.35 + 0.22 * legend_rows) / fig_height, 1, 1])     # top = 1: tight_layout then reserves room for the suptitle itself

        iter_tag = '-'.join(str(i) for i in sorted(iter_vals))
        layout_tag = 'horiz' if transpose_plot_layout else 'vert'
        self._save_figure(
            os.path.join(self.dir_path_export, f'{export_name}_{scen}_iter{iter_tag}_{layout_tag}.png'),
            plot_width * n_cols,
            fig_height,
        )
        plt.close(fig)

        return top_nodes

    def excfeedin_freq_TS(self,
                        scen,
                        freq = 'weekly',
                        title = 'Excess Feed-in - Frequency Time Series',
                        export_name = 'excfeedin_freq_TS',
                        gridnode_list: list = None,
                        n_worstnodes: int = None,
                        iter_list: list = None,
                        y_label_excess = 'Excess feed-in (kWh)',
                        y_label_share = 'Share (%)',
                        y_range_excess: tuple | None = None,        # (min, max) of the excess feed-in axis, e.g. (0, 650000); None = auto scale
                        excess_rgb_line = (214, 39, 40),
                        nodes_share_rgb_line = (31, 119, 180),
                        houses_share_rgb_line = (44, 160, 44),
                        linewidth = 1.5,
                        opacity = 0.6,
                        legend_loc = 'upper left',
                        plot_width_func = None,
                        plot_height_func = None,):

        # if freq not in ('daily', 'weekly'):                                        # 'hourly' added
        #     raise ValueError("freq must be 'daily' or 'weekly'")
        # period_hours = 24 if freq == 'daily' else 24 * 7
        # x_label = 'Day of year' if freq == 'daily' else 'Week of year'
        if freq not in ('hourly', 'daily', 'weekly'):
            raise ValueError("freq must be 'hourly', 'daily' or 'weekly'")
        period_hours = {'hourly': 1, 'daily': 24, 'weekly': 24 * 7}[freq]
        x_label = {'hourly': 'Hour of year', 'daily': 'Day of year', 'weekly': 'Week of year'}[freq]

        iter_vals = self._resolve_iter_list(scen, iter_list)
        topo_counts = self._topo_egid_counts(scen)
        total_houses = topo_counts.get_column('n_egid').sum()

        for iter_val in iter_vals:
            gridnode_df, iter_label = self._load_gridnode_iter_df(scen, iter_val)
            gridnode_df = gridnode_df.with_columns(
                (((pl.col('t_int') - 1) // period_hours) + 1).alias('period')
            )
            total_nodes = gridnode_df.get_column('grid_node').n_unique()

            # excess feed-in trace, restricted to the selected node subset
            if gridnode_list is not None:
                nodes_for_excess = list(gridnode_list)
            elif n_worstnodes is not None:
                nodes_for_excess = (
                    gridnode_df
                    .group_by('grid_node')
                    .agg(pl.col('feedin_atnode_loss_kW').sum().alias('total_loss_kW'))
                    .sort('total_loss_kW', descending=True)
                    .head(n_worstnodes)
                    .get_column('grid_node')
                    .to_list()
                )
            else:
                nodes_for_excess = None

            excess_df = gridnode_df if nodes_for_excess is None else gridnode_df.filter(pl.col('grid_node').is_in(nodes_for_excess))
            period_excess = (
                excess_df
                .group_by('period')
                .agg(pl.col('feedin_atnode_loss_kW').sum().alias('excess_kWh'))
            )

            # node / house prevalence, always computed across all nodes in the scenario
            node_period_loss = (
                gridnode_df
                .group_by(['period', 'grid_node'])
                .agg(pl.col('feedin_atnode_loss_kW').sum().alias('node_period_loss_kWh'))
            )
            nodes_with_excess = (
                node_period_loss
                .filter(pl.col('node_period_loss_kWh') > 0)
                .join(topo_counts, on='grid_node', how='left')
                .group_by('period')
                .agg([
                    pl.len().alias('n_nodes_excess'),
                    pl.col('n_egid').sum().alias('n_houses_excess'),
                ])
            )

            period_stats = (
                gridnode_df
                .select('period')
                .unique()
                .join(period_excess, on='period', how='left')
                .join(nodes_with_excess, on='period', how='left')
                .fill_null(0)
                .with_columns([
                    (pl.col('n_nodes_excess') / total_nodes * 100).alias('node_share_pct'),
                    (pl.col('n_houses_excess') / total_houses * 100).alias('house_share_pct'),
                ])
                .sort('period')
            )

            periods = period_stats.get_column('period').to_numpy()
            excess_vals = period_stats.get_column('excess_kWh').to_numpy()
            node_share_vals = period_stats.get_column('node_share_pct').to_numpy()
            house_share_vals = period_stats.get_column('house_share_pct').to_numpy()

            plot_width = self.plot_width if plot_width_func is None else plot_width_func
            plot_height = self.plot_height if plot_height_func is None else plot_height_func
            _, ax1 = plt.subplots(figsize=(plot_width, plot_height))
            ax2 = ax1.twinx()

            line1, = ax1.plot(periods, excess_vals, color=self._rgb_to_mpl(excess_rgb_line), linewidth=linewidth, alpha=opacity, label='excess feed-in')
            line2, = ax2.plot(periods, node_share_vals, color=self._rgb_to_mpl(nodes_share_rgb_line), linewidth=linewidth, linestyle='--', alpha=opacity, label='nodes with excess (%)')
            line3, = ax2.plot(periods, house_share_vals, color=self._rgb_to_mpl(houses_share_rgb_line), linewidth=linewidth, linestyle=':', alpha=opacity, label='houses in excess nodes (%)')

            ax1.set_xlabel(x_label)
            ax1.set_ylabel(y_label_excess)
            ax2.set_ylabel(y_label_share)
            ax2.set_ylim(0, 100)
            if y_range_excess is not None:
                ax1.set_ylim(*y_range_excess)
                if excess_vals.max() > y_range_excess[1]:
                    print(f'excfeedin_freq_TS: iter {iter_label} excess feed-in peaks at {excess_vals.max():,.0f} kWh, above y_range_excess {y_range_excess} -> line cut off.')
            ax1.set_title(f'{title} (iter {iter_label})')
            ax1.legend(handles=[line1, line2, line3], loc=legend_loc)
            plt.tight_layout()
            self._save_figure(
                os.path.join(self.dir_path_export, f'{export_name}_{freq}_{scen}_iter{iter_label}.png'),
                plot_width,
                plot_height,
            )
            plt.close()

            # LaTeX table of the plotted values, same file name as the png; style as the tables in WPv3 main.tex (|l r r|, \hline, ' as thousands separator)
            period_col = {'hourly': 'Hour', 'daily': 'Day', 'weekly': 'Week'}[freq]
            tex_rows = [
                f"    {int(p)} & {e:,.0f}".replace(',', "'") + f" & {n:.1f} & {h:.1f} \\\\"
                for p, e, n, h in zip(periods, excess_vals, node_share_vals, house_share_vals)
            ]
            scen_tex = scen.replace('_', r'\_')
            tex_lines = [
                r'\begin{table}[thb!]',
                r'    \centering',
                r'    \scriptsize    % 53 weekly rows: \footnotesize is ~1 cm too tall for one page in WPv3 (12pt, 3.4 cm margins)',
                r'\begin{tabular}{|l r r r|}',
                r'    \hline',
                rf'    \textbf{{{period_col}}} & \textbf{{Excess feed-in (kWh)}} & \textbf{{Nodes (\%)}} & \textbf{{Houses (\%)}} \\',
                r'    \hline',
                *tex_rows,
                r'    \hline',
                r'\end{tabular}',
                rf'    \caption{{{{\footnotesize {freq.capitalize()} excess feed-in and share of grid nodes / houses with excess feed-in, {scen_tex}, iteration {iter_label}. Nodes: share of grid nodes with excess feed-in in the {period_col.lower()}; Houses: share of houses connected to these nodes.}}}}',
                rf'    \label{{tab:{export_name}_{freq}_{scen}_iter{iter_label}}}',
                r'\end{table}',
            ]
            tex_path = os.path.join(self.dir_path_export, f'{export_name}_{freq}_{scen}_iter{iter_label}.tex')
            with open(tex_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(tex_lines) + '\n')
            print(f'LaTeX file written: {tex_path}')


class BatteryBuffer_WorstWeek(_PlotExportMixin):
    def worstnode_worstweek(self,
                            scen,
                            title = 'Excess Feedin ("Worst Week")',
                            export_name = 'worstnode_worstweek',
                            gridnode = None,
                            excess_feedin_pegid = True,
                            x_label = 'Hour of year',
                            y_label = 'Excess Feed-in (kW)',
                            y_scaling = 1.0,
                            rgb_line = (200, 50, 50),
                            legend_loc = 'upper left',
                            plot_width_func = None,
                            plot_height_func = None,):

        topo = json.load(open(os.path.join(self.data_path, 'pvalloc', scen, 'zMC1', 'topo_egid.json'), 'r'))
        gridnode_df = pl.read_parquet(os.path.join(self.data_path, 'pvalloc', scen, 'zMC1', 'gridnode_df.parquet'))

        topo_rows = []
        for k, v in topo.items():
            topo_rows.append({
                'EGID': k,
                'grid_node': v['grid_node'],
            })
        topo_df = pl.DataFrame(topo_rows)

        if gridnode is None:
            worst_node = (
                gridnode_df
                .group_by('grid_node')
                .agg(pl.col('feedin_atnode_loss_kW').sum().alias('total_loss_kW'))
                .sort('total_loss_kW', descending=True)
                .get_column('grid_node')
                .item(0)
            )
        else:
            worst_node = gridnode

        worst_node_df = (
            gridnode_df
            .filter(pl.col('grid_node') == worst_node)
            .sort('t_int')
            .to_pandas()
            .reset_index(drop=True)
        )

        worst_node_df['loss_7d_kW'] = worst_node_df['feedin_atnode_loss_kW'].rolling(168).sum()
        worst_idx = worst_node_df['loss_7d_kW'].idxmax()

        worst_start = worst_node_df.loc[worst_idx, 't_int'] - 167
        worst_end   = worst_node_df.loc[worst_idx, 't_int']

        negid_worstnode = topo_df.filter(pl.col('grid_node') == worst_node).get_column('EGID').count()
        worst_week_df = worst_node_df.loc[worst_node_df['t_int'].between(worst_start, worst_end)].copy()
        if negid_worstnode <= 0:
            raise ValueError(f'No EGIDs mapped to grid node {worst_node}.')

        if excess_feedin_pegid is True:
            worst_week_df['feedin_atnode_loss_kW'] = (
                worst_week_df['feedin_atnode_loss_kW'] / negid_worstnode * y_scaling
            )

        # find the actual worst day (max daily loss) within the worst week
        _ww = worst_node_df.loc[worst_node_df['t_int'].between(worst_start, worst_end)].copy()
        _ww['day'] = (_ww['t_int'] - 1) // 24 + 1
        _worst_day = _ww.groupby('day')['feedin_atnode_loss_kW'].sum().idxmax()
        worst_peakweek1_start = (_worst_day - 1) * 24 + 1
        worst_peakweek1_end   = _worst_day * 24

        def _fmt_ch(val, d=1):
            return f'{val:,.{d}f}'.replace(',', "'")

        def _node_peak_stats(node, node_df_pl, topo_df_pl):
            ndf = (
                node_df_pl
                .filter(pl.col('grid_node') == node)
                .sort('t_int')
                .to_pandas()
                .reset_index(drop=True)
            )
            ndf['loss_7d_kW'] = ndf['feedin_atnode_loss_kW'].rolling(168).sum()
            idx = ndf['loss_7d_kW'].idxmax()
            w_start = ndf.loc[idx, 't_int'] - 167
            w_end   = ndf.loc[idx, 't_int']
            ww = ndf.loc[ndf['t_int'].between(w_start, w_end)].copy()
            ww['day'] = (ww['t_int'] - 1) // 24 + 1
            worst_day = ww.groupby('day')['feedin_atnode_loss_kW'].sum().idxmax()
            t_peak_start = (worst_day - 1) * 24 + 1
            t_peak_end   = worst_day * 24
            peak_date = pd.Timestamp('2025-01-01') + pd.to_timedelta(worst_day - 1, unit='D')
            peak_df = ndf.loc[ndf['t_int'].between(t_peak_start, t_peak_end)].copy()
            n_egid = topo_df_pl.filter(pl.col('grid_node') == node).get_column('EGID').count()
            return {
                'peak_loss':      peak_df['feedin_atnode_loss_kW'].sum(),
                'peak_netdemand': peak_df['netdemand_kW'].sum(),
                'n_egid':         n_egid,
                'peak_day_str':   peak_date.strftime('%d.%m.'),
            }

        top5_nodes = (
            gridnode_df
            .group_by('grid_node')
            .agg(pl.col('feedin_atnode_loss_kW').sum().alias('total_loss_kW'))
            .sort('total_loss_kW', descending=True)
            .head(5)
            .get_column('grid_node')
            .to_list()
        )

        replacements = {
            'figure_filename':      f'{export_name}_{scen}.png',
            'hist_figure_filename': f'hist_avgloss_pEGID_{scen}.png',
            'node1_color_rgb':      f'{rgb_line[0]},{rgb_line[1]},{rgb_line[2]}',
        }
        for i, node in enumerate(top5_nodes, start=1):
            s = _node_peak_stats(node, gridnode_df, topo_df)
            replacements[f'node_{i}']                = node
            replacements[f'peak_day_{i}']            = s['peak_day_str']
            replacements[f'total_excess_feedin_{i}'] = _fmt_ch(s['peak_loss'])
            replacements[f'n_houses_{i}']            = s['n_egid']
            replacements[f'avg_feedin_p_house_{i}']  = _fmt_ch(s['peak_loss'] / s['n_egid'])
            replacements[f'avg_demand_p_house_{i}']  = _fmt_ch(s['peak_netdemand'] / s['n_egid'])

        # also keep the original single-node keys (node 1 = worst node) for backwards compat
        replacements['worst_node'] = top5_nodes[0]

        self._write_latex_from_template(
            template_file='latex_table_template__worstnode_worstweek.txt',
            export_file='worstweek_node_peak.txt',
            replacements=replacements,
        )

        scen_color = (rgb_line[0] / 255, rgb_line[1] / 255, rgb_line[2] / 255)
        plot_width = self.plot_width if plot_width_func is None else plot_width_func
        plot_height = self.plot_height if plot_height_func is None else plot_height_func

        plt.figure(figsize=(plot_width, plot_height))
        sns.lineplot(
            data=worst_week_df,
            x='t_int',
            y='feedin_atnode_loss_kW',
            marker='',
            color=scen_color,
            linewidth=1.5,
            alpha=self.line_opacity,
            label=f'grid node {worst_node}',
        )

        # highlight the actual worst day with a red band behind the line
        ax = plt.gca()
        try:
            ax.axvspan(worst_peakweek1_start - 0.5, worst_peakweek1_end + 0.5, color='red', alpha=0.15, zorder=0)
        except Exception:
            pass
        plt.xlabel(x_label)
        plt.ylabel(y_label)
        plt.title(title)
        plt.legend(title=None, loc=legend_loc)
        plt.tight_layout()
        self._save_figure(
            os.path.join(self.dir_path_export, f'{export_name}_{scen}.png'),
            plot_width,
            plot_height,
        )
        plt.close()


    # copied from src/visualization_static/visualization_static.py (static_plotter_class.hist_avgloss_pEGID), only scen has no default
    def hist_avgloss_pEGID(self,
                            scen,
                            title = 'Average Excess Feed-in per House',
                            export_name = 'hist_avgloss_pEGID',
                            x_label = 'Excess Feed-in per House in 24h (kWh)',
                            y_label = 'Frequency (n Houses)',
                            hist_rgb =  (200, 50, 50),
                            x_example_tick = None,
                            x_example_str = '',
                            plot_width_func = None,
                            plot_height_func = None,
                            ):

        topo = json.load(open(os.path.join(self.data_path, 'pvalloc', scen, 'zMC1', 'topo_egid.json'), 'r'))
        gridnode_df = pl.read_parquet(os.path.join(self.data_path, 'pvalloc', scen, 'zMC1', 'gridnode_df.parquet'))

        topo_rows = []
        for k, v in topo.items():
            topo_rows.append({
                'EGID': k,
                'grid_node': v['grid_node'],
            })
        topo_df = pl.DataFrame(topo_rows)

        # worst day per node
        gridnode_day_df = (
            gridnode_df
            .with_columns(((pl.col('t_int') - 1) // 24 + 1).alias('day'))
            .sort(['grid_node', 't_int'], )
            )
        worst_per_node_day_df = (
            gridnode_df
            .with_columns(
                ((pl.col('t_int') - 1) // 24 + 1).alias('day')
            )
            .group_by(['grid_node', 'day'])
            .agg(pl.col('feedin_atnode_loss_kW').sum().alias('loss_day_kW'))
            .sort(['grid_node', 'loss_day_kW'], descending=[False, True])
            .group_by('grid_node', maintain_order=True)
            .first()
            .sort('loss_day_kW', descending=True)
        )
        worst_node751 = gridnode_day_df.filter(
            (pl.col('grid_node') == '751') &
            (pl.col('day') == 118)
            # (pl.col('t_int') >= 2809 + 10)
            )
        worst_node751['feedin_atnode_loss_kW'].sum() # 2809 + 10 = 2819, 2819 - 1 = 2818, 2818 / 24 = 117.4167, day = 118

        # Histogramm, avg. excess feedin p. house
        negid_node_df = topo_df.group_by('grid_node').agg(pl.col('EGID').count().alias('nEGID'))
        worst_day_df = worst_per_node_day_df.join(negid_node_df, on='grid_node', how='left')
        worst_day_df = worst_day_df.with_columns(
            (pl.col('loss_day_kW') / pl.col('nEGID')).alias('avg_loss_per_house_kW')
        )
        hist_excfeedin_df = worst_day_df.filter(
            pl.col('avg_loss_per_house_kW') > 0
        )

        scen_color = (hist_rgb[0] / 255, hist_rgb[1] / 255, hist_rgb[2] / 255)
        plot_width = self.plot_width if plot_width_func is None else plot_width_func
        plot_height = self.plot_height if plot_height_func is None else plot_height_func
        plt.figure(figsize=(plot_width, plot_height))

        sns.histplot(
            data=hist_excfeedin_df.to_pandas(),
            x='avg_loss_per_house_kW',
            bins=15,
            color = scen_color,
            alpha=0.6,
        )
        # sns.kdeplot(
        #     data=hist_excfeedin_df.to_pandas(),
        #     x='avg_loss_per_house_kW',
        #     color = scen_color,
        #     alpha=0.2,
        # )
        if x_example_tick is not None:
            ax = plt.gca()
            ax.axvline(x=x_example_tick, color='black', linewidth=1.2, linestyle='--', zorder=5, ymax=0.80)
            ax.text(
                x_example_tick, 0.82, f'{x_example_str}{x_example_tick}',
                transform=ax.get_xaxis_transform(),
                ha='center', va='bottom',
                fontsize=8, color='black',
            )

        plt.xlabel(x_label)
        plt.ylabel(y_label)
        plt.title(title)
        plt.tight_layout()
        # plt.show()
        self._save_figure(os.path.join(self.dir_path_export, f'{export_name}_{scen}.png'), plot_width, plot_height)
        plt.close()


        plt.figure(figsize=(plot_width, plot_height))
        # sns.kdeplot(
        #     data=hist_excfeedin_df.to_pandas(),
        #     x='nEGID',
        #     color = scen_color,
        #     alpha=0.6,
        #     fill=True,
        # )
        sns.histplot(
            data=hist_excfeedin_df.to_pandas(),
            x='nEGID',
            color = scen_color,
            bins=15,
            alpha=0.6,
        )
        plt.xlabel('Number of Houses per Grid Node')
        plt.ylabel('Density')
        plt.title('Distribution of Houses per Grid Node')
        plt.tight_layout()
        # plt.show()
        self._save_figure(os.path.join(self.dir_path_export, f'distribution_houses_per_gridnode_{scen}.png'), plot_width, plot_height)
        plt.close()


    # replaced by maxbatterycap_to_buffer_private (left panel) and maxbatterycap_DSO_avoid_gridupgrade; the 'time to fully discharge' panel is dropped
    # def maxbatterycap_to_buffer(self,
    #                             scen = 'pvalloc_LRG7_fixpv2023_max_kev',
    #                             nodes: list = None,
    #                             start_date = '2025-01-01',
    #                             n_days_buffer: int = 14,
    #                             title = 'Battery Buffer Capacity',
    #                             export_name = 'maxbatterycap_to_buffer',
    #                             x_label_capacity = 'Buffer duration (days)',
    #                             x_label_empty = 'Days until battery empties',
    #                             y_label = 'Battery capacity needed (kWh)',
    #                             linewidth = 1.5,
    #                             marker = 'o',
    #                             opacity = 0.6,
    #                             legend_loc = 'upper left',
    #                             plot_width_func = None,
    #                             plot_height_func = None,):

    #     gridnode_df = pl.read_parquet(os.path.join(self.data_path, 'pvalloc', scen, 'zMC1', 'gridnode_df.parquet'))
    #     topo = json.load(open(os.path.join(self.data_path, 'pvalloc', scen, 'zMC1', 'topo_egid.json'), 'r'))
    #     topo_df_list = []
    #     for k,v in topo.items():
    #         rows = {
    #             'EGID':         k,
    #             'grid_node':    v.get('grid_node'),
    #             'inst_TF':      v['pv_inst']['inst_TF']
    #             }
    #         topo_df_list.append(rows)
    #     topo_df = pl.DataFrame(topo_df_list)


    #     if nodes is None:
    #         nodes = (
    #             gridnode_df
    #             .group_by('grid_node')
    #             .agg(pl.col('feedin_atnode_loss_kW').sum().alias('total_loss_kW'))
    #             .sort('total_loss_kW', descending=True)
    #             .head(5)
    #             .get_column('grid_node')
    #             .to_list()
    #         )

    #     t_max = int(gridnode_df.get_column('t_int').max())
    #     start_ts = pd.Timestamp(start_date)
    #     year_start = pd.Timestamp(year=start_ts.year, month=1, day=1)
    #     t_start = int((start_ts - year_start) / pd.Timedelta(hours=1)) + 1
    #     if not (1 <= t_start <= t_max):
    #         raise ValueError(f'start_date {start_date} falls outside the available t_int range (1..{t_max}) for scen {scen}.')

    #     days_range = list(range(1, n_days_buffer + 1))
    #     node_colors = dict(zip(nodes, sns.color_palette(n_colors=len(nodes))))

    #     capacities_by_node = {}
    #     empty_days_by_node = {}

    #     for node in nodes:
    #         node_df = (
    #             gridnode_df
    #             .filter(pl.col('grid_node') == node)
    #             .sort('t_int')
    #             .to_pandas()
    #             .set_index('t_int')
    #             .reindex(range(1, t_max + 1), fill_value=0.0)
    #         )
    #         loss_hourly = node_df['feedin_atnode_loss_kW'].to_numpy()
    #         # netdemand_kW already reflects demand net of self-consumption; only the
    #         # positive part draws down the battery, negative hours (still exporting) don't.
    #         drain_cumsum = np.cumsum(node_df['netdemand_kW'].clip(lower=0).to_numpy())

    #         n_pv_houses_node = topo_df.filter(
    #             (pl.col('grid_node') == node) & 
    #             (pl.col('inst_TF') == True)
    #         ).get_column('EGID').count()

    #         capacities = []
    #         empty_days = []
    #         for d in days_range:
    #             window_end = t_start + d * 24 - 1
    #             capacity = float(loss_hourly[t_start - 1: window_end].sum())

    #             capacities.append(capacity / n_pv_houses_node if n_pv_houses_node > 0 else np.nan)

    #             window_end_idx = min(window_end, t_max)
    #             base_cum = drain_cumsum[window_end_idx - 1] if window_end_idx >= 1 else 0.0
    #             future_cum = drain_cumsum[window_end_idx:] - base_cum
    #             idx = np.searchsorted(future_cum, capacity, side='left')

    #             if capacity <= 0:
    #                 empty_days.append(0.0)
    #             elif idx >= len(future_cum):
    #                 empty_days.append(np.nan)
    #             else:
    #                 prev_cum = future_cum[idx - 1] if idx > 0 else 0.0
    #                 step_drain = future_cum[idx] - prev_cum
    #                 frac = (capacity - prev_cum) / step_drain if step_drain > 0 else 1.0
    #                 empty_days.append((idx + frac) / 24.0)

    #         capacities_by_node[node] = capacities
    #         empty_days_by_node[node] = empty_days

    #     plot_width = self.plot_width if plot_width_func is None else plot_width_func
    #     plot_height = self.plot_height if plot_height_func is None else plot_height_func
    #     fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(plot_width * 2, plot_height), sharey=True)

    #     for node in nodes:
    #         color = node_colors[node]
    #         ax_left.plot(days_range, capacities_by_node[node], color=color, marker=marker, linewidth=linewidth, alpha=opacity, label=f'node {node}')
    #         ax_right.plot(empty_days_by_node[node], capacities_by_node[node], color=color, marker=marker, linewidth=linewidth, alpha=opacity)

    #     ax_left.set_xlabel(x_label_capacity)
    #     ax_left.set_ylabel(y_label)
    #     ax_left.set_title('Capacity to buffer excess feed-in')
    #     ax_left.set_xlim(1, n_days_buffer)
    #     ax_left.legend(loc=legend_loc)

    #     ax_right.set_xlabel(x_label_empty)
    #     ax_right.set_title('Time to fully discharge')

    #     fig.suptitle(f'{title} ({scen}, start {start_ts.date()})')
    #     plt.tight_layout()
    #     self._save_figure(
    #         os.path.join(self.dir_path_export, f'{export_name}_{scen}.png'),
    #         plot_width * 2,
    #         plot_height,
    #     )
    #     plt.close()


    def maxbatterycap_to_buffer_private(self,
                                        node_date_dict: dict,
                                        scen = 'pvalloc_LRG7_fixpv2023_max_kev',
                                        iter_list: list = None,
                                        n_days_buffer: int = 14,
                                        fig_n_col: int = 2,
                                        share_y_axis: bool = True,
                                        title = 'Battery Buffer Capacity',
                                        export_name = 'maxbatterycap_to_buffer_private',
                                        x_label = 'Buffer duration (days)',
                                        y_label = 'Battery capacity needed per PV house (kWh)',
                                        linewidth = 1.5,
                                        marker = 'o',
                                        opacity = 0.6,
                                        legend_loc = 'upper left',
                                        plot_width_func = None,
                                        plot_height_func = None,):
        """
        Battery a private PV house needs to store all excess feed-in of its node (feedin_atnode_loss_kW, kWh per PV house)
        for 1..n_days_buffer days, starting at the node's own date: node_date_dict = {'751': '2025-07-17', ...}
        (str or pd.Timestamp; only month / day / hour count, t_int is the hour of the year).
        One subplot per item of iter_list, at most fig_n_col subplots per row, as many rows as needed:
          None -> zMC1/gridnode_df.parquet (final state), PV houses = inst_TF in topo_egid.json
          i    -> pred_gridprem_node_by_M/gridnode_df_{i}.parquet, written at the START of iteration i (installations up to i-1),
                  PV houses = pre-existing (info_source pv_df) + built by the model with iter_round < i (pred_inst_df.parquet)
        plot_width_func / plot_height_func: size of ONE subplot.
        """
        if not node_date_dict:
            raise ValueError('maxbatterycap_to_buffer_private: node_date_dict is empty.')
        iter_vals = [None] if iter_list is None else list(iter_list)
        if not iter_vals:
            raise ValueError('maxbatterycap_to_buffer_private: iter_list is empty.')

        mc_path = os.path.join(self.data_path, 'pvalloc', scen, 'zMC1')

        # houses with PV status and build iteration ----------
        topo = json.load(open(os.path.join(mc_path, 'topo_egid.json'), 'r'))
        topo_df = pl.DataFrame([
            {
                'EGID':         k,
                'grid_node':    v.get('grid_node'),
                'inst_TF':      v['pv_inst']['inst_TF'],
                'info_source':  v['pv_inst']['info_source'],
            } for k, v in topo.items()
        ])
        pred_inst_egid = (
            pl.read_parquet(os.path.join(mc_path, 'pred_inst_df.parquet'), columns=['EGID', 'iter_round'])
            .group_by('EGID')
            .agg([
                pl.col('iter_round').n_unique().alias('n_iter_round'),
                pl.col('iter_round').first().cast(pl.Int64).alias('iter_round'),
            ])
        )
        multi_iter = pred_inst_egid.filter(pl.col('n_iter_round') > 1).get_column('EGID').to_list()
        if multi_iter:
            raise ValueError(f'maxbatterycap_to_buffer_private: {len(multi_iter)} houses of {scen} have more than one iter_round in pred_inst_df, e.g. {multi_iter[:5]}.')
        topo_df = topo_df.join(pred_inst_egid.drop('n_iter_round'), on='EGID', how='left')
        no_iter = topo_df.filter((pl.col('info_source') == 'alloc_algorithm') & pl.col('iter_round').is_null()).get_column('EGID').to_list()
        if no_iter:
            raise ValueError(f'maxbatterycap_to_buffer_private: {len(no_iter)} houses of {scen} are built by the model in topo_egid.json but have no iter_round in pred_inst_df, e.g. {no_iter[:5]}.')

        if any(i is not None for i in iter_vals):
            trange = pl.read_parquet(os.path.join(mc_path, 'trange_prediction.parquet'))

        # start hour (t_int) per node, as in the old maxbatterycap_to_buffer ----------
        nodes = list(node_date_dict.keys())
        start_by_node = {}
        for node, start_date in node_date_dict.items():
            start_ts = pd.Timestamp(start_date)
            year_start = pd.Timestamp(year=start_ts.year, month=1, day=1)
            start_by_node[node] = (int((start_ts - year_start) / pd.Timedelta(hours=1)) + 1, start_ts)

        days_range = list(range(1, n_days_buffer + 1))
        node_colors = dict(zip(nodes, sns.color_palette(n_colors=len(nodes))))

        plot_width  = self.plot_width  if plot_width_func  is None else plot_width_func
        plot_height = self.plot_height if plot_height_func is None else plot_height_func
        n_cols = min(fig_n_col, len(iter_vals))
        n_rows = int(np.ceil(len(iter_vals) / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(plot_width * n_cols, plot_height * n_rows), squeeze=False, sharey=share_y_axis)
        for ax in axes.flat[len(iter_vals):]:
            ax.set_visible(False)

        for i_ax, iter_val in enumerate(iter_vals):
            ax = axes.flat[i_ax]
            if iter_val is None:
                gridnode_path = os.path.join(mc_path, 'gridnode_df.parquet')
                iter_title = 'final'
                pv_mask = pl.col('inst_TF') == True
            else:
                iter_val = int(iter_val)
                gridnode_path = os.path.join(mc_path, 'pred_gridprem_node_by_M', f'gridnode_df_{iter_val}.parquet')
                if not os.path.exists(gridnode_path):
                    raise FileNotFoundError(f'No gridnode_df exported for iteration {iter_val} of {scen} ({gridnode_path}).')
                date_row = trange.filter(pl.col('n_iter') == iter_val)
                if date_row.height != 1:
                    raise ValueError(f'maxbatterycap_to_buffer_private: {date_row.height} rows with n_iter == {iter_val} in trange_prediction.parquet of {scen}, expected 1.')
                iter_title = f"iter {iter_val} ({date_row.get_column('date')[0].date()})"
                # gridnode_df_<i> = grid after the installations up to iteration i-1
                pv_mask = ((pl.col('inst_TF') == True) & (pl.col('info_source') != 'alloc_algorithm')) | (pl.col('iter_round') < iter_val)

            gridnode_df = pl.read_parquet(gridnode_path, columns=['grid_node', 't_int', 'feedin_atnode_loss_kW'])
            t_max = int(gridnode_df.get_column('t_int').max())
            nodes_in_df = set(gridnode_df.get_column('grid_node').unique().to_list())
            missing_nodes = [n for n in nodes if n not in nodes_in_df]
            if missing_nodes:
                raise ValueError(f'maxbatterycap_to_buffer_private: nodes {missing_nodes} not in {gridnode_path}.')
            n_pv_by_node = dict(topo_df.filter(pv_mask).group_by('grid_node').agg(pl.len()).iter_rows())

            for node in nodes:
                t_start, start_ts = start_by_node[node]
                if not (1 <= t_start <= t_max) or (t_start + n_days_buffer * 24 - 1 > t_max):
                    raise ValueError(f'maxbatterycap_to_buffer_private: node {node}, start {start_ts.date()} + {n_days_buffer} days falls outside the available t_int range (1..{t_max}) of {scen}.')

                loss_hourly = (
                    gridnode_df
                    .filter(pl.col('grid_node') == node)
                    .sort('t_int')
                    .to_pandas()
                    .set_index('t_int')
                    .reindex(range(1, t_max + 1), fill_value=0.0)
                    ['feedin_atnode_loss_kW']
                    .to_numpy()
                )
                n_pv_houses_node = n_pv_by_node.get(node, 0)

                capacities = []
                for d in days_range:
                    window_end = t_start + d * 24 - 1
                    capacity = float(loss_hourly[t_start - 1: window_end].sum())
                    capacities.append(capacity / n_pv_houses_node if n_pv_houses_node > 0 else np.nan)

                ax.plot(days_range, capacities, color=node_colors[node], marker=marker, linewidth=linewidth, alpha=opacity,
                        label=f'node {node} (start {start_ts.date()}, {n_pv_houses_node} PV houses)')
            del gridnode_df

            ax.set_title(iter_title, fontsize='medium')
            ax.set_xlabel(x_label)
            ax.set_xlim(1, n_days_buffer)
            ax.legend(loc=legend_loc, fontsize='small')

        for ax in axes[:, 0]:
            ax.set_ylabel(y_label)

        fig.suptitle(f'{title} ({scen})')
        plt.tight_layout()
        iter_tag = '-'.join('final' if i is None else str(int(i)) for i in iter_vals)
        self._save_figure(
            os.path.join(self.dir_path_export, f'{export_name}_{scen}_iter{iter_tag}.png'),
            plot_width * n_cols,
            plot_height * n_rows,
        )
        plt.close(fig)


    def maxbatterycap_DSO_avoid_gridupgrade(self,
                                            scen = 'pvalloc_LRG7_fixpv2023_max_kev',
                                            nodes: list = None,
                                            iter_list: list = None,
                                            fig_n_col: int = 2,
                                            share_y_axis: bool = True,
                                            title = 'Battery capacity to absorb a full day of excess feed-in',
                                            export_name = 'maxbatterycap_DSO_avoid_gridupgrade',
                                            x_label = 'Days, ranked from least to most excess feed-in',
                                            y_label = 'Battery capacity needed at node (kWh)',
                                            linewidth = 1.5,
                                            opacity = 0.8,
                                            legend_loc = 'upper left',
                                            plot_width_func = None,
                                            plot_height_func = None,):
        """
        DSO view: battery at the grid node that absorbs ALL excess feed-in (feedin_atnode_loss_kW) of a day, so the node
        needs no grid upgrade on that day. Per node the daily excess (kWh, calendar day 00-24h) is sorted ascending:
        x = 1 the most harmless day, x = 365 the worst day. y(x) = capacity that fully absorbs the excess on x of the
        365 days (a battery that covers day x also covers every milder day). Absolute kWh at the node, one line per node.
        Assumptions: battery empty at 00:00 every day (discharged overnight), charging power (kW) not limited.
        One subplot per item of iter_list, at most fig_n_col subplots per row, as many rows as needed:
          None -> zMC1/gridnode_df.parquet (final state)
          i    -> pred_gridprem_node_by_M/gridnode_df_{i}.parquet, written at the START of iteration i (installations up to i-1)
        nodes list -> one line per node (same colours in every subplot).
        nodes None -> two lines over ALL nodes of the iteration instead: each node's days are ranked on their own, then at every
                      rank x the curves are averaged (1) plainly and (2) weighted by the houses per node (all houses of the node
                      in topo_egid.json, with or without PV).
        plot_width_func / plot_height_func: size of ONE subplot.
        """
        iter_vals = [None] if iter_list is None else list(iter_list)
        if not iter_vals:
            raise ValueError('maxbatterycap_DSO_avoid_gridupgrade: iter_list is empty.')

        mc_path = os.path.join(self.data_path, 'pvalloc', scen, 'zMC1')
        if any(i is not None for i in iter_vals):
            trange = pl.read_parquet(os.path.join(mc_path, 'trange_prediction.parquet'))

        # file + subplot title per iteration ----------
        iter_files = []
        for iter_val in iter_vals:
            if iter_val is None:
                iter_files.append((os.path.join(mc_path, 'gridnode_df.parquet'), 'final'))
                continue
            iter_val = int(iter_val)
            gridnode_path = os.path.join(mc_path, 'pred_gridprem_node_by_M', f'gridnode_df_{iter_val}.parquet')
            if not os.path.exists(gridnode_path):
                raise FileNotFoundError(f'No gridnode_df exported for iteration {iter_val} of {scen} ({gridnode_path}).')
            date_row = trange.filter(pl.col('n_iter') == iter_val)
            if date_row.height != 1:
                raise ValueError(f'maxbatterycap_DSO_avoid_gridupgrade: {date_row.height} rows with n_iter == {iter_val} in trange_prediction.parquet of {scen}, expected 1.')
            iter_files.append((gridnode_path, f"iter {iter_val} ({date_row.get_column('date')[0].date()})"))

        all_nodes = nodes is None
        if all_nodes:
            topo = json.load(open(os.path.join(mc_path, 'topo_egid.json'), 'r'))
            n_houses_by_node = dict(
                pl.DataFrame([{'grid_node': v.get('grid_node')} for v in topo.values()])
                .group_by('grid_node').agg(pl.len())
                .iter_rows()
            )
            mean_colors = sns.color_palette(n_colors=2)
        else:
            node_colors = dict(zip(nodes, sns.color_palette(n_colors=len(nodes))))

        plot_width  = self.plot_width  if plot_width_func  is None else plot_width_func
        plot_height = self.plot_height if plot_height_func is None else plot_height_func
        n_cols = min(fig_n_col, len(iter_vals))
        n_rows = int(np.ceil(len(iter_vals) / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(plot_width * n_cols, plot_height * n_rows), squeeze=False, sharey=share_y_axis)
        for ax in axes.flat[len(iter_vals):]:
            ax.set_visible(False)

        for i_ax, (gridnode_path, iter_title) in enumerate(iter_files):
            ax = axes.flat[i_ax]
            gridnode_df = pl.read_parquet(gridnode_path, columns=['grid_node', 't_int', 'feedin_atnode_loss_kW'])
            nodes_in_df = set(gridnode_df.get_column('grid_node').unique().to_list())
            if all_nodes:
                plot_nodes = sorted(nodes_in_df)
                no_houses = [n for n in plot_nodes if n not in n_houses_by_node]
                if no_houses:
                    raise ValueError(f'maxbatterycap_DSO_avoid_gridupgrade: nodes {no_houses[:10]} of {gridnode_path} have no houses in topo_egid.json of {scen} -> no weight.')
            else:
                plot_nodes = nodes
                missing_nodes = [n for n in nodes if n not in nodes_in_df]
                if missing_nodes:
                    raise ValueError(f'maxbatterycap_DSO_avoid_gridupgrade: nodes {missing_nodes} not in {gridnode_path}.')

            t_max = int(gridnode_df.get_column('t_int').max())
            if t_max % 24 != 0:
                raise ValueError(f'maxbatterycap_DSO_avoid_gridupgrade: t_int runs to {t_max} in {gridnode_path}, not a multiple of 24 -> no whole days.')
            n_days = t_max // 24
            x_days = np.arange(1, n_days + 1)

            daily_sorted_list = []
            for node in plot_nodes:
                loss_hourly = (
                    gridnode_df
                    .filter(pl.col('grid_node') == node)
                    .sort('t_int')
                    .to_pandas()
                    .set_index('t_int')
                    .reindex(range(1, t_max + 1), fill_value=0.0)
                    ['feedin_atnode_loss_kW']
                    .to_numpy()
                )
                daily_sorted = np.sort(loss_hourly.reshape(n_days, 24).sum(axis=1))     # kWh per calendar day, most harmless day first
                if all_nodes:
                    daily_sorted_list.append(daily_sorted)
                    continue
                n_days_excess = int((daily_sorted > 0).sum())
                ax.plot(x_days, daily_sorted, color=node_colors[node], linewidth=linewidth, alpha=opacity,
                        label=f'node {node} (n days with excess: {n_days_excess})')
            del gridnode_df

            if all_nodes:
                curves = np.vstack(daily_sorted_list)                                   # rows = nodes (plot_nodes order), columns = rank x
                n_houses = np.array([n_houses_by_node[n] for n in plot_nodes], dtype=float)
                n_nodes_excess = int((curves[:, -1] > 0).sum())                         # worst day > 0 -> node has excess at all
                ax.plot(x_days, curves.mean(axis=0), color=mean_colors[0], linewidth=linewidth, alpha=opacity,
                        label=f'mean over {len(plot_nodes)} nodes ({n_nodes_excess} with excess)')
                ax.plot(x_days, np.average(curves, axis=0, weights=n_houses), color=mean_colors[1], linewidth=linewidth, alpha=opacity,
                        label=f'mean weighted by houses per node ({int(n_houses.sum())} houses)')

            ax.set_xlim(1, n_days)
            ax.set_xlabel(x_label)
            ax.set_title(iter_title, fontsize='medium')
            ax.legend(loc=legend_loc, fontsize='small')

        # after all subplots are drawn: set_ylim(bottom=0) freezes the top at the data seen so far (with sharey: of every subplot drawn until then)
        for ax in axes.flat[:len(iter_vals)]:
            ax.set_ylim(bottom=0)
        for ax in axes[:, 0]:
            ax.set_ylabel(y_label)

        fig_height = plot_height * n_rows
        fig.suptitle(f'{title} ({scen})')
        fig.text(0.5, 0.005, 'Assumed: battery empty at 00:00 every day; charging power (kW) not limited.',
                 ha='center', va='bottom', fontsize='x-small', color='grey')
        plt.tight_layout(rect=[0, 0.2 / fig_height, 1, 1])        # 0.2 inch at the bottom for the note

        iter_tag = '-'.join('final' if i is None else str(int(i)) for i in iter_vals)
        self._save_figure(
            os.path.join(self.dir_path_export, f'{export_name}_{scen}_iter{iter_tag}.png'),
            plot_width * n_cols,
            fig_height,
        )
        plt.close(fig)

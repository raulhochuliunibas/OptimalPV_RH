import os
import glob
import json
import polars as pl
import matplotlib.pyplot as plt


class ExampleHouses():
    """
    Example houses (single EGIDs) in the final state of a pvalloc run: an overview table of chosen EGIDs, the pick of a typical EGID per house group
    and the demand time series of chosen EGIDs.

    Reuses the PostAnalysis attributes data_path, dir_path_export, plot_width, plot_height and example_houses_cache (dict, set to {} in PostAnalysis.__init__),
    and _save_figure (_PlotExportMixin, inherited by PostAnalysis through WorstNodes).
    """

    # ---------------- example houses ----------------
    def create_example_houses_table(self,
                                    scen,
                                    egid_list: list,
                                    export_table: bool = True,
                                    export_name = 'example_houses_table',
                                    ):
        """
        Overview table of single houses (EGIDs) in the final state of a pvalloc run (zMC1/topo_egid.json), one row per EGID in the order of egid_list.
        Annual values (kWh) are sums over the 8760 hours of topo_time_subdf/topo_subdf_*.parquet, computed per house the same way pvalloc does
        (pvalloc_core, grid node update):
          - pvprod:      poss_pvprod_kW * share_pvprod_used of the partitions WITH panels in the final topo (dfuid_w_inst_tuples), summed over partitions per hour
          - demand:      demand_kW of the house (incl. heat pump demand if TECspec_add_heatpump_demand_TF), once per hour (repeated on every partition row)
          - selfconsum:  min(pvprod, demand) * TECspec_self_consumption_ifapplicable, per hour
          - feedin:      pvprod - selfconsum, per hour (before any peak shaving)
        Columns:
          EGID, house_type ('SFH' / 'MFH' = gwr_info.sfhmfh_typ, as used for the demand profiles: gklas 1121 double / row houses count as MFH),
          roof_area_m2 (all solkat partitions), demand_kWh, heatpump, pv_capacity_kWp (pv_inst.TotalPower, 0 without installation),
          pv_source ('pv_df' = existing before the simulation, 'alloc_algorithm' = built by the model, '' = no installation),
          pvprod_kWh, selfconsum_kWh, feedin_kWh
        Returns the table (pl.DataFrame); export_table = True also prints it and writes <export_name>_<scen>.csv and a LaTeX table <export_name>_<scen>.txt
        (style of the example houses table in WPv3 main.tex; heatpump shown as '+ HP' in the type column, EGID and pv_source left out) to dir_path_export.
        """
        egid_list = [str(egid) for egid in egid_list]          # topo keys are str
        egid_ser = pl.Series('EGID', egid_list)
        if egid_ser.len() == 0:
            raise ValueError('create_example_houses_table: egid_list is empty.')
        if egid_ser.is_duplicated().any():
            raise ValueError(f'create_example_houses_table: egid_list has duplicates: {egid_ser.filter(egid_ser.is_duplicated()).unique().to_list()}')

        # import ----------------
        scen_path = os.path.join(self.data_path, 'pvalloc', scen)
        with open(os.path.join(scen_path, 'zMC1', 'topo_egid.json'), 'r', encoding='utf-8') as f:
            topo = json.load(f)
        missing_egids = [egid for egid in egid_list if egid not in topo]
        if missing_egids:
            raise KeyError(f'create_example_houses_table: EGIDs not in zMC1/topo_egid.json of {scen}: {missing_egids}')

        with open(os.path.join(scen_path, 'pvalloc_sett.json'), 'r', encoding='utf-8') as f:
            pvalloc_sett = json.load(f)
        selfconsum_factor = pvalloc_sett['TECspec_self_consumption_ifapplicable']
        if pvalloc_sett['GRID_peak_shaving_enabled_tupl'][0]:
            print(f'create_example_houses_table: peak shaving is on in {scen}; feedin_kWh is the feed-in BEFORE peak shaving.')

        subdf_paths = glob.glob(os.path.join(scen_path, 'topo_time_subdf', 'topo_subdf_*.parquet'))
        if not subdf_paths:
            raise FileNotFoundError(f'create_example_houses_table: no topo_time_subdf/topo_subdf_*.parquet in {scen_path}')

        # static values + installed partitions from the final topo ----------------
        static_rows, inst_rows = [], []
        for pos, egid in enumerate(egid_list):
            v = topo[egid]
            static_rows.append({
                'pos':             pos,
                'EGID':            egid,
                'house_type':      v['gwr_info']['sfhmfh_typ'],
                'roof_area_m2':    float(sum(part['FLAECHE'] for part in v['solkat_partitions'].values())),
                'heatpump':        v['gwr_info']['heating_system'] == 'heatpump',
                'pv_capacity_kWp': float(v['pv_inst']['TotalPower']),
                'pv_source':       v['pv_inst']['info_source'],
            })
            for tpl in v['pv_inst']['dfuid_w_inst_tuples']:        # (tuple_names, df_uid, share_pvprod_used, kWpeak); kWpeak 0 = partition without panels
                if tpl[3] > 0.0:
                    inst_rows.append({'EGID': egid, 'df_uid': tpl[1], 'share_pvprod_used': float(tpl[2])})
        static_df = pl.DataFrame(static_rows)
        inst_map  = pl.DataFrame(inst_rows, schema={'EGID': pl.String, 'df_uid': pl.String, 'share_pvprod_used': pl.Float64})

        # annual values from the hourly time series (one file at a time) ----------------
        annual_list = []
        for path in subdf_paths:
            annual_list.append(
                pl.scan_parquet(path)
                .select(['EGID', 'df_uid', 't_int', 'demand_kW', 'poss_pvprod_kW'])
                .filter(pl.col('EGID').is_in(egid_list))
                .join(inst_map.lazy(), on=['EGID', 'df_uid'], how='left')
                .with_columns((pl.col('poss_pvprod_kW') * pl.col('share_pvprod_used').fill_null(0.0)).alias('pvprod_kW'))  # partition not in inst_map = no panels = no production (as in pvalloc)
                .group_by(['EGID', 't_int'])
                .agg([
                    pl.col('demand_kW').first().alias('demand_kW'),
                    pl.col('pvprod_kW').sum().alias('pvprod_kW'),
                ])
                .with_columns((pl.min_horizontal(['pvprod_kW', 'demand_kW']) * selfconsum_factor).alias('selfconsum_kW'))
                .group_by('EGID')
                .agg([
                    pl.len().alias('n_hours'),
                    pl.col('demand_kW').sum().alias('demand_kWh'),
                    pl.col('pvprod_kW').sum().alias('pvprod_kWh'),
                    pl.col('selfconsum_kW').sum().alias('selfconsum_kWh'),
                ])
                .collect()
            )
        annual_df = pl.concat(annual_list)

        if annual_df.get_column('EGID').is_duplicated().any():
            raise ValueError(f'create_example_houses_table: EGIDs split over more than one topo_subdf file: {annual_df.filter(pl.col("EGID").is_duplicated()).get_column("EGID").unique().to_list()}')
        not_found = sorted(set(egid_list) - set(annual_df.get_column('EGID').to_list()))
        if not_found:
            raise ValueError(f'create_example_houses_table: EGIDs without time series in topo_time_subdf of {scen}: {not_found}')
        not_full_year = annual_df.filter(pl.col('n_hours') != 8760)
        if not_full_year.height > 0:
            raise ValueError(f'create_example_houses_table: EGIDs without 8760 hours: {not_full_year.select(["EGID", "n_hours"]).to_dicts()}')

        table = (
            static_df
            .join(annual_df.drop('n_hours'), on='EGID', how='left')
            .with_columns((pl.col('pvprod_kWh') - pl.col('selfconsum_kWh')).alias('feedin_kWh'))
            .sort('pos')
            .select(['EGID', 'house_type', 'roof_area_m2', 'demand_kWh', 'heatpump', 'pv_capacity_kWp', 'pv_source',
                     'pvprod_kWh', 'selfconsum_kWh', 'feedin_kWh'])
        )

        # print + export ----------------
        if export_table:
            with pl.Config(tbl_formatting='ASCII_FULL_CONDENSED', tbl_cols=-1, tbl_rows=-1, tbl_width_chars=250, float_precision=1):
                print(f'\nexample houses ({scen}):\n{table}')
            export_path = os.path.join(self.dir_path_export, f'{export_name}_{scen}.csv')
            table.write_csv(export_path, float_precision=2)
            print(f'exported: {export_path}')

            # LaTeX table, style as the example houses table in WPv3 main.tex (|l r ...|, \hline, units in the cells, ' as thousands separator)
            tex_rows = []
            for row in table.iter_rows(named=True):
                tex_rows.append((
                    f"    {row['house_type']}{' + HP' if row['heatpump'] else ''}"
                    f" & {row['roof_area_m2']:,.0f} m\\textsuperscript{{2}}"
                    f" & {row['demand_kWh']:,.1f} kWh"
                    f" & {row['pv_capacity_kWp']:,.2f} kWp"
                    f" & {row['pvprod_kWh']:,.1f} kWh"
                    f" & {row['selfconsum_kWh']:,.1f} kWh"
                    f" & {row['feedin_kWh']:,.1f} kWh \\\\"
                ).replace(',', "'"))
            scen_tex = scen.replace('_', r'\_')
            tex_lines = [
                r'\begin{table}[thb!]',
                r'    \centering',
                r'    \footnotesize',
                r'    \setlength{\tabcolsep}{5pt}',          # default 6pt: 7 columns are ~2pt wider than \linewidth of WPv3 main.tex (12pt, 3.4cm margins)
                r'\begin{tabular}{|l r r r r r r|}',
                r'    \hline',
                r'    \textbf{Type}',
                r'    & \textbf{Roof Area}',
                r'    & \textbf{Ann. Demand}',
                r'    & \textbf{PV kWp}',
                r'    & \textbf{Ann. Prod.}',
                r'    & \textbf{Self-cons.}',
                r'    & \textbf{Feed-in}',
                r'    \\',
                r'    \hline',
                *tex_rows,
                r'    \hline',
                r'\end{tabular}',
                rf'    \caption{{{{\footnotesize Annual values of the example houses (HP = heat pump), {scen_tex}.}}}}',
                rf'    \label{{tab:{export_name}_{scen}}}',
                r'\end{table}',
            ]
            tex_path = os.path.join(self.dir_path_export, f'{export_name}_{scen}.txt')
            with open(tex_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(tex_lines) + '\n')
            print(f'LaTeX file written: {tex_path}')

        return table


    def get_example_egid(self,
                         scen,
                         house_type: str,
                         heatpump: bool,
                         mean_type: str,
                         no_current_installation: bool = True,
                         match_cols: tuple = ('demand_kWh', 'roof_area_m2'),
                         ):
        """
        Returns the EGID (str) of the most typical house of a group, in the final state of a pvalloc run.
          - group:    house_type ('SFH' / 'MFH', gwr_info.sfhmfh_typ) and heatpump (True / False); with no_current_installation = True only houses
                      without PV before the simulation (pv_source != 'pv_df'; a house on which the model built PV is kept)
          - typical:  the house closest to the group's 'average' or 'median' (mean_type) of every column in match_cols (columns of create_example_houses_table);
                      distance = sum over match_cols of |value - center| / center, ties -> lowest EGID (string sort)
        The table of ALL houses is built once per scen (one pass over topo_time_subdf, ~1.5 min) and kept in self.example_houses_cache.
        """
        if house_type not in ('SFH', 'MFH'):
            raise ValueError(f"get_example_egid: house_type must be 'SFH' or 'MFH', not {house_type!r}")
        if mean_type not in ('average', 'median'):
            raise ValueError(f"get_example_egid: mean_type must be 'average' or 'median', not {mean_type!r}")

        if scen not in self.example_houses_cache:
            with open(os.path.join(self.data_path, 'pvalloc', scen, 'zMC1', 'topo_egid.json'), 'r', encoding='utf-8') as f:
                all_egids = list(json.load(f).keys())
            self.example_houses_cache[scen] = self.create_example_houses_table(scen = scen, egid_list = all_egids, export_table = False)
        houses_df = self.example_houses_cache[scen]

        group_df = houses_df.filter((pl.col('house_type') == house_type) & (pl.col('heatpump') == heatpump))
        if no_current_installation:
            group_df = group_df.filter(pl.col('pv_source') != 'pv_df')
        if group_df.height == 0:
            raise ValueError(f'get_example_egid: no house in {scen} with house_type={house_type}, heatpump={heatpump}, no_current_installation={no_current_installation}')

        center = {col: (group_df.get_column(col).mean() if mean_type == 'average' else group_df.get_column(col).median()) for col in match_cols}
        pick = (
            group_df
            .with_columns(pl.sum_horizontal([((pl.col(col) - center[col]) / center[col]).abs() for col in match_cols]).alias('dist_to_center'))
            .sort(['dist_to_center', 'EGID'])
            .row(0, named=True)
        )

        center_str = ', '.join(f'{col} {center[col]:.1f}' for col in match_cols)
        pick_str   = ', '.join(f'{col} {pick[col]:.1f}'   for col in match_cols)
        print(f'get_example_egid ({scen}): {house_type}, heatpump={heatpump}, no_current_installation={no_current_installation} ({group_df.height} houses); '
              f'{mean_type}: {center_str} -> EGID {pick["EGID"]}: {pick_str}')
        return pick['EGID']


    def demand_freq_TS(self,
                       scen,
                       egid_list: list,
                       freq = 'weekly',
                       title = 'Demand Profile',
                       export_name = 'demand_freq_TS',
                       y_label = 'Demand (kWh)',
                       linewidth = 1.5,
                       opacity = 0.8,
                       legend_loc = 'best',
                       legend_fontsize = 'small',
                       plot_width_func = None,
                       plot_height_func = None,):
        """
        Annual demand time series of single houses (EGIDs), one line per EGID, per hour or summed per day / week (freq = 'hourly' / 'daily' / 'weekly').
          - demand:  demand_kW of the house in topo_time_subdf/topo_subdf_*.parquet (incl. heat pump demand if TECspec_add_heatpump_demand_TF),
                     once per hour (repeated on every partition row), as in create_example_houses_table
          - periods: as in excfeedin_freq_TS, period = (t_int - 1) // 1, 24 or 168 + 1, but only complete periods are plotted: with 'weekly' the last
                     period (53) holds only the last 24 hours of the year and would show as a drop to ~1/7 of a week -> left out (printed)
          - legend:  house type ('SFH' / 'MFH', gwr_info.sfhmfh_typ), '+ HP' with a heat pump, and the EGID in a smaller font (mathtext subscript),
                     from zMC1/topo_egid.json
        Writes <export_name>_<freq>_<scen>.png to dir_path_export.
        """
        if freq not in ('hourly', 'daily', 'weekly'):
            raise ValueError("demand_freq_TS: freq must be 'hourly', 'daily' or 'weekly'")
        period_hours = {'hourly': 1, 'daily': 24, 'weekly': 24 * 7}[freq]
        x_label = {'hourly': 'Hour of year', 'daily': 'Day of year', 'weekly': 'Week of year'}[freq]

        egid_list = [str(egid) for egid in egid_list]          # topo keys are str
        egid_ser = pl.Series('EGID', egid_list)
        if egid_ser.len() == 0:
            raise ValueError('demand_freq_TS: egid_list is empty.')
        if egid_ser.is_duplicated().any():
            raise ValueError(f'demand_freq_TS: egid_list has duplicates: {egid_ser.filter(egid_ser.is_duplicated()).unique().to_list()}')

        # import ----------------
        scen_path = os.path.join(self.data_path, 'pvalloc', scen)
        with open(os.path.join(scen_path, 'zMC1', 'topo_egid.json'), 'r', encoding='utf-8') as f:
            topo = json.load(f)
        missing_egids = [egid for egid in egid_list if egid not in topo]
        if missing_egids:
            raise KeyError(f'demand_freq_TS: EGIDs not in zMC1/topo_egid.json of {scen}: {missing_egids}')

        subdf_paths = glob.glob(os.path.join(scen_path, 'topo_time_subdf', 'topo_subdf_*.parquet'))
        if not subdf_paths:
            raise FileNotFoundError(f'demand_freq_TS: no topo_time_subdf/topo_subdf_*.parquet in {scen_path}')

        # hourly demand per house (one file at a time) ----------------
        demand_hourly_df = pl.concat([
            pl.scan_parquet(path)
            .select(['EGID', 't_int', 'demand_kW'])
            .filter(pl.col('EGID').is_in(egid_list))
            .group_by(['EGID', 't_int'])
            .agg(pl.col('demand_kW').first().alias('demand_kW'))
            .collect()
            for path in subdf_paths
        ])

        n_hours_df = demand_hourly_df.group_by('EGID').agg(pl.len().alias('n_hours'))
        not_found = sorted(set(egid_list) - set(n_hours_df.get_column('EGID').to_list()))
        if not_found:
            raise ValueError(f'demand_freq_TS: EGIDs without time series in topo_time_subdf of {scen}: {not_found}')
        not_full_year = n_hours_df.filter(pl.col('n_hours') != 8760)      # > 8760 = EGID split over more than one topo_subdf file
        if not_full_year.height > 0:
            raise ValueError(f'demand_freq_TS: EGIDs without exactly 8760 hours: {not_full_year.to_dicts()}')

        demand_period_df = (
            demand_hourly_df
            .with_columns((((pl.col('t_int') - 1) // period_hours) + 1).alias('period'))
            .group_by(['EGID', 'period'])
            .agg([
                pl.col('demand_kW').sum().alias('demand_kWh'),
                pl.len().alias('n_hours'),
            ])
            .sort(['EGID', 'period'])
        )
        incomplete_periods = demand_period_df.filter(pl.col('n_hours') != period_hours).get_column('period').unique().sort().to_list()
        if incomplete_periods:
            print(f'demand_freq_TS: {freq} periods {incomplete_periods} have fewer than {period_hours} hours -> left out of the plot.')
            demand_period_df = demand_period_df.filter(pl.col('n_hours') == period_hours)

        # plot ----------------
        plot_width = self.plot_width if plot_width_func is None else plot_width_func
        plot_height = self.plot_height if plot_height_func is None else plot_height_func
        _, ax = plt.subplots(figsize=(plot_width, plot_height))

        for egid in egid_list:
            egid_df = demand_period_df.filter(pl.col('EGID') == egid)
            gwr_info = topo[egid]['gwr_info']
            label = f"{gwr_info['sfhmfh_typ']}{' + HP' if gwr_info['heating_system'] == 'heatpump' else ''}" + rf" $_{{\mathregular{{(EGID\ {egid})}}}}$"   # subscript = smaller font for the EGID
            ax.plot(egid_df.get_column('period').to_numpy(), egid_df.get_column('demand_kWh').to_numpy(),
                    linewidth=linewidth, alpha=opacity, label=label)

        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_ylim(bottom=0)
        ax.set_title(title)
        ax.legend(loc=legend_loc, fontsize=legend_fontsize)
        plt.tight_layout()
        self._save_figure(
            # os.path.join(self.dir_path_export, f'{export_name}_{freq}_{scen}.png'),
            os.path.join(self.dir_path_export, f'{export_name}_{freq}.png'),
            plot_width,
            plot_height,
        )
        plt.close()

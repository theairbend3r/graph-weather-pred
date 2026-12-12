import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Data Preprocessing
    """)


@app.cell
def _():
    import marimo as mo

    import io
    import zipfile
    from pathlib import Path
    from datetime import datetime, timezone

    import numpy as np
    import polars as pl

    import cartopy as cpy
    import seaborn as sns
    import matplotlib.pyplot as plt

    return Path, cpy, datetime, io, mo, pl, plt, sns, timezone, zipfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load data

    **Source:** Column descriptions taken from hourly KNMI station data.

    | Column | Unit | Description |
    |:--|:--|:--|
    | `station_id` | — | Station number |
    | `YYYYMMDD` | date | Date |
    | `HH` | 1–24 | Hour (UT); see codes below |
    | `DD` | degrees | Mean wind direction over the 10 minutes before the observation timestamp; see codes below |
    | `FH` | 0.1 m/s | Mean wind speed over the hour before the observation timestamp |
    | `FF` | 0.1 m/s | Mean wind speed over the 10 minutes before the observation timestamp |
    | `FX` | 0.1 m/s | Maximum wind gust (3-second mean wind speed) in the preceding hour |
    | `T` | 0.1 °C | Temperature at 1.50 m at the time of observation |
    | `T10N` | 0.1 °C | Minimum temperature at 0.10 m over the preceding 6 hours |
    | `TD` | 0.1 °C | Dew point temperature at 1.50 m at the time of observation |
    | `SQ` | 0.1 h | Sunshine duration during the hour, calculated from global radiation (−1 = < 0.05 h) |
    | `Q` | J/cm² | Global radiation during the hour |
    | `DR` | 0.1 h | Precipitation duration during the hour |
    | `RH` | 0.1 mm | Hourly precipitation amount (−1 = < 0.05 mm) |
    | `P` | 0.1 hPa | Air pressure reduced to mean sea level, at the time of observation |
    | `VV` | code | Horizontal visibility at the time of observation; see codes below |
    | `N` | octants | Cloud cover at the time of observation (9 = sky invisible) |
    | `U` | % | Relative humidity at 1.50 m at the time of observation |
    | `WW` | 00–99 | Present weather code for the hour, observed visually (WW) or automatically (WaWa); see [KNMI weather codes](https://cdn.knmi.nl/knmi/pdf/bibliotheek/scholierenpdf/weercodes_Nederland.pdf) |
    | `IX` | code | Indicator for how the weather code was observed; see codes below |
    | `M` | 0/1 | Fog in the preceding hour and/or at the time of observation |
    | `R` | 0/1 | Rain in the preceding hour and/or at the time of observation |
    | `S` | 0/1 | Snow in the preceding hour and/or at the time of observation |
    | `O` | 0/1 | Thunder in the preceding hour and/or at the time of observation |
    | `Y` | 0/1 | Ice formation in the preceding hour and/or at the time of observation |

    **Codes**

    - **`HH`**: hours are in UT; 12 UT = 13 CET = 14 CEST. Hour 05 covers 04:00–05:00 UT.
    - **`DD`**: 360 = north, 90 = east, 180 = south, 270 = west, 0 = calm, 990 = variable.
    - **`VV`**: 0 = < 100 m, 1 = 100–200 m, 2 = 200–300 m, …, 49 = 4900–5000 m, 50 = 5–6 km, 56 = 6–7 km, 57 = 7–8 km, …, 79 = 29–30 km, 80 = 30–35 km, 81 = 35–40 km, …, 89 = > 70 km.
    - **`IX`**: 1 = manned, recorded (visual code); 2, 3 = manned, omitted (no significant weather / no data); 4 = automatic, recorded (visual code); 5, 6 = automatic, omitted (no significant weather / no data); 7 = automatic,



    <hr>

    ```
    YYYYMMDD  = datum (YYYY=jaar,MM=maand,DD=dag) / date (YYYY=year,MM=month,DD=day)
    HH        = tijd (HH=uur, UT.12 UT=13 MET, 14 MEZT. Uurvak 05 loopt van 04.00 UT tot 5.00 UT / time (HH uur/hour, UT. 12 UT=13 MET, 14 MEZT. Hourly division 05 runs from 04.00 UT to 5.00 UT
    DD        = Windrichting (in graden) gemiddeld over de laatste 10 minuten van het afgelopen uur (360=noord, 90=oost, 180=zuid, 270=west, 0=windstil, 990=veranderlijk) / Mean wind direction (in degrees) for the 10-minute period preceding the observation time stamp (360=north, 90=east, 180=south, 270=west, 0=calm, 990=variable)
    FH        = Windsnelheid (in 0.1 m/s) gemiddeld over het afgelopen uur / Mean wind speed (in 0.1 m/s) for the hour preceding the observation time stamp
    FF        = Windsnelheid (in 0.1 m/s) gemiddeld over de laatste 10 minuten van het afgelopen uur / Mean wind speed (in 0.1 m/s) for the 10-minute period preceding the observation time stamp
    FX        = Hoogste windstoot (3 seconde gemiddelde windsnelheid; in 0.1 m/s) gemeten in het afgelopen uur / Maximum wind gust (3 second mean wind speed; in 0.1 m/s) in the preceding hour
    T         = Temperatuur (in 0.1 graden Celsius) op 1.50 m hoogte tijdens de waarneming / Temperature (in 0.1 degrees Celsius) at 1.50 m at the time of observation
    T10N      = Minimumtemperatuur (in 0.1 graden Celsius) op 10 cm hoogte in de afgelopen 6 uur / Minimum temperature (in 0.1 degrees Celsius) at 0.1 m inthe preceding 6-hour period
    TD        = Dauwpuntstemperatuur (in 0.1 graden Celsius) op 1.50 m hoogte tijdens de waarneming / Dew point temperature (in 0.1 degrees Celsius) at 1.50 m at the time of observation
    SQ        = Duur van de zonneschijn (in 0.1 uren) per uurvak, berekend uit globale straling  (-1 for <0.05 uur) / Sunshine duration (in 0.1 hour) during the hourly division, calculated from global radiation (-1 for <0.05 hour)
    Q         = Globale straling (in J/cm2) per uurvak / Global radiation (in J/cm2) during the hourly division
    DR        = Duur van de neerslag (in 0.1 uur) per uurvak / Precipitation duration (in 0.1 hour) during the hourly division
    RH        = Uursom van de neerslag (in 0.1 mm) (-1 voor <0.05 mm) / Hourly precipitation amount (in 0.1 mm) (-1 for <0.05 mm)
    P         = Luchtdruk (in 0.1 hPa) herleid naar zeeniveau, tijdens de waarneming / Air pressure (in 0.1 hPa) reduced to mean sea level, at the time of observation
    VV        = Horizontaal zicht tijdens de waarneming (0=minder dan 100m, 1=100-200m, 2=200-300m,..., 49=4900-5000m, 50=5-6km, 56=6-7km, 57=7-8km, ..., 79=29-30km, 80=30-35km, 81=35-40km,..., 89=meer dan 70km) / Horizontal visibility at the time of observation (0=less than 100m, 1=100-200m, 2=200-300m,..., 49=4900-5000m, 50=5-6km, 56=6-7km, 57=7-8km, ..., 79=29-30km, 80=30-35km, 81=35-40km,..., 89=more than 70km)
    N         = Bewolking (bedekkingsgraad van de bovenlucht in achtsten), tijdens de waarneming (9=bovenlucht onzichtbaar) / Cloud cover (in octants), at the time of observation (9=sky invisible)
    U         = Relatieve vochtigheid (in procenten) op 1.50 m hoogte tijdens de waarneming / Relative atmospheric humidity (in percents) at 1.50 m at the time of observation
    WW        = Weercode (00-99), visueel(WW) of automatisch(WaWa) waargenomen, voor het actuele weer of het weer in het afgelopen uur. Zie https://cdn.knmi.nl/knmi/pdf/bibliotheek/scholierenpdf/weercodes_Nederland.pdf / Present weather code (00-99), description for the hourly division.
    IX        = Weercode indicator voor de wijze van waarnemen op een bemand of automatisch station (1=bemand gebruikmakend van code uit visuele waarnemingen, 2,3=bemand en weggelaten (geen belangrijk weersverschijnsel, geen gegevens), 4=automatisch en opgenomen (gebruikmakend van code uit visuele waarnemingen), 5,6=automatisch en weggelaten (geen belangrijk weersverschijnsel, geen gegevens), 7=automatisch gebruikmakend van code uit automatische waarnemingen) / Indicator present weather code (1=manned and recorded (using code from visual observations), 2,3=manned and omitted (no significant weather phenomenon to report, not available), 4=automatically recorded (using code from visual observations), 5,6=automatically omitted (no significant weather phenomenon to report, not available), 7=automatically set (using code from automated observations)
    M         = Mist 0=niet voorgekomen, 1=wel voorgekomen in het voorgaande uur en/of tijdens de waarneming / Fog 0=no occurrence, 1=occurred during the preceding hour and/or at the time of observation
    R         = Regen 0=niet voorgekomen, 1=wel voorgekomen in het voorgaande uur en/of tijdens de waarneming / Rainfall 0=no occurrence, 1=occurred duringthe preceding hour and/or at the time of observation
    S         = Sneeuw 0=niet voorgekomen, 1=wel voorgekomen in het voorgaande uur en/of tijdens de waarneming / Snow 0=no occurrence, 1=occurred during the preceding hour and/or at the time of observation
    O         = Onweer 0=niet voorgekomen, 1=wel voorgekomen in het voorgaande uur en/of tijdens de waarneming / Thunder  0=no occurrence, 1=occurred during the preceding hour and/or at the time of observation
    Y         = IJsvorming 0=niet voorgekomen, 1=wel voorgekomen in het voorgaande uur en/of tijdens de waarneming / Ice formation 0=no occurrence, 1=occurred during the preceding hour and/or at the time of observation

    ```
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Station meta information
    """)


@app.cell
def _(pl):
    def featch_knmi_station_metadata(
        url="https://www.daggegevens.knmi.nl/klimatologie/uurgegevens",
        save_path="./data/stations.parquet",
    ):
        import re
        import urllib.parse
        import urllib.request

        data = urllib.parse.urlencode(
            {
                "stns": "ALL",
                "vars": "T",
                "start": "2024010101",
                "end": "2024010102",
            }
        ).encode()

        with urllib.request.urlopen(
            url,
            data=data,
            timeout=60,
        ) as r:
            text = r.read().decode("latin-1")

        pat = re.compile(
            r"^#\s*(\d+):?\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+(.+?)\s*$"
        )
        rows = [
            m.groups() for line in text.splitlines() if (m := pat.match(line))
        ]

        stations_meta = pl.DataFrame(
            rows,
            schema=["station_id", "lon", "lat", "alt", "name"],
            orient="row",
        ).with_columns(
            pl.col("station_id").cast(pl.Int32),
            pl.col("lon", "lat", "alt").cast(pl.Float64),
            pl.col("name").str.to_titlecase(),
        )

        stations_meta.write_parquet(save_path)
        print(f"Saved station meta data at = {save_path}")

    # featch_knmi_station_metadata(
    #     url="https://www.daggegevens.knmi.nl/klimatologie/uurgegevens",
    #     save_path="./data/stations_meta.parquet",
    # )
    stations_meta = pl.read_parquet("./data/stations_meta.parquet")
    stations_meta
    return (stations_meta,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Weather data
    """)


@app.cell
def _(Path, io, pl, zipfile):
    def read_knmi_zip(data_dir: Path) -> pl.DataFrame:
        with zipfile.ZipFile(data_dir) as zf:
            txt_name = next(n for n in zf.namelist() if n.endswith(".txt"))
            text = zf.read(txt_name).decode("latin-1")

        lines = text.splitlines()
        start = next(
            i for i, line in enumerate(lines) if line.startswith("# STN")
        )
        header = lines[start].lstrip("# ")
        rows = [line for line in lines[start + 1 :] if line.strip()]

        df = pl.read_csv(
            io.StringIO("\n".join([header, *rows])), infer_schema_length=0
        )
        df = df.rename({c: c.strip() for c in df.columns}).with_columns(
            pl.all().str.strip_chars().replace("", None).cast(pl.Int32)
        )

        return df

    # read raw zipfiles and concat together (multiple stations, multiple decades)
    # zip_paths = sorted(DATA_DIR.glob("uurgeg_*.zip"))
    # df = pl.concat([read_knmi_zip(p) for p in zip_paths])
    # df.write_parquet("./data/knmi_data.parquet")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Create a datetime column
    """)


@app.cell
def _(pl):
    df = pl.read_parquet("./data/knmi_data.parquet")

    df = (
        df.with_columns(
            datetime=(
                pl.col("YYYYMMDD")
                .cast(pl.String)
                .str.strptime(pl.Date, "%Y%m%d")
                .cast(pl.Datetime)
                + pl.duration(hours=pl.col("HH"))
            ).dt.replace_time_zone("UTC")
        )
        .sort("STN", "datetime")
        .select(
            pl.selectors.by_index(0, 1),
            "datetime",
            ~(pl.selectors.by_index(0, 1) | pl.selectors.by_name("datetime")),
        )
    )

    rename_col_dict = {
        "STN": "station_id",
        # temperature / humidity
        "T": "temp_c",
        "TD": "dewpoint_c",
        "T10N": "temp_min_10cm_6h_c",
        "U": "rel_humidity_pct",
        # wind
        "DD": "wind_dir_deg",
        "FH": "wind_speed_hourly_ms",
        "FF": "wind_speed_10min_ms",
        "FX": "wind_gust_max_ms",
        # pressure / radiation / sun
        "P": "pressure_msl_hpa",
        "Q": "radiation_wm2",
        "SQ": "sunshine_h",
        # precipitation
        "RH": "precip_mm_h",
        "DR": "precip_duration_h",
        # sky / visibility
        "N": "cloud_cover_octants",
        "VV": "visibility_code",
        "WW": "present_weather_code_h",
        "IX": "how_weather_code_observed",
        # event flags (0/1, preceding hour)
        "M": "fog",
        "R": "rain",
        "S": "snow",
        "O": "thunder",
        "Y": "ice",
    }

    df = df.rename(
        {k: v for k, v in rename_col_dict.items() if k in df.columns}
    )
    return (df,)


@app.cell
def _(df):
    df


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Exploration
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Missing hours per station

    How many hours (entire rows) are missing per station over the whole duration?
    """)


@app.cell
def _(datetime, timezone):
    dt_start = datetime(2001, 1, 1, 1, tzinfo=timezone.utc)
    dt_end = datetime(2026, 11, 1, 0, tzinfo=timezone.utc)
    return dt_end, dt_start


@app.cell
def _(df, dt_end, dt_start, pl):
    expected_datetimes = df.select(
        pl.datetime_range(dt_start, dt_end, "1h").alias("datetime")
    )

    stations_unique = df.select("station_id").unique().sort("station_id")

    missing_hours_per_station = (
        stations_unique.join(expected_datetimes, how="cross")
        .join(
            df.select("station_id", "datetime"),
            on=["station_id", "datetime"],
            how="anti",
        )
        .sort("station_id", "datetime")
    )

    missing_hours_summary = (
        stations_unique.join(
            missing_hours_per_station.group_by("station_id").agg(
                missing_hours=pl.len()
            ),
            on="station_id",
            how="left",
        )
        .with_columns(pl.col("missing_hours").fill_null(0))
        .with_columns(
            pct_missing=(
                pl.col("missing_hours") / expected_datetimes.height * 100
            ).round(2)
        )
        .sort("pct_missing", descending=True)
    )

    missing_hours_summary
    return (missing_hours_summary,)


@app.cell
def _(missing_hours_summary, pl):
    stations_with_missing_hours = missing_hours_summary.filter(
        pl.col("pct_missing") > 0
    )["station_id"].to_list()

    stations_with_missing_hours
    return (stations_with_missing_hours,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Null sensor values per station

    How many sensor values (columns) are null per station over the whole duration?
    """)


@app.cell
def _(df, dt_end, dt_start, pl):
    feature_cols = [
        c
        for c in df.columns
        if c not in ("station_id", "YYYYMMDD", "HH", "datetime")
    ]

    feature_nonnull_pct = (
        df.filter(pl.col("datetime").is_between(dt_start, dt_end))
        .group_by("station_id")
        .agg(
            [
                (pl.col(c).is_not_null().mean() * 100).round(1).alias(c)
                for c in feature_cols
            ]
        )
        .sort("station_id")
    )

    feature_nonnull_pct
    return (feature_nonnull_pct,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### All stations on a map
    """)


@app.cell
def _(cpy, plt):
    def plot_basemap_nl(figsize, ax=None):

        nl_extent = [3.2, 7.3, 50.7, 53.7]
        if ax is None:
            fig, ax = plt.subplots(
                figsize=figsize,
                subplot_kw={"projection": cpy.crs.PlateCarree()},
                constrained_layout=True,
            )
        else:
            fig = ax.figure

        ax.set_extent(nl_extent)
        ax.add_feature(cpy.feature.LAND, facecolor="#f2f2f2")
        ax.add_feature(cpy.feature.COASTLINE.with_scale("10m"), linewidth=0.6)
        ax.add_feature(
            cpy.feature.BORDERS.with_scale("10m"), linewidth=0.5, linestyle=":"
        )

        return fig, ax

    return (plot_basemap_nl,)


@app.cell
def _(pl, plot_basemap_nl, sns):
    def plot_stations_on_map_nl(
        df: pl.DataFrame,
        title: str,
        hue: str | None = None,
        palette: dict[str, str] | None = None,
        figsize: tuple[int, int] = (15, 15),
    ):
        required = {"station_id", "lat", "lon"} | ({hue} if hue else set())
        missing = required - set(df.columns)

        assert not missing, f"df is missing columns: {sorted(missing)}"

        fig, ax = plot_basemap_nl(figsize=figsize, ax=None)

        sns.scatterplot(
            data=df.to_pandas(),
            x="lon",
            y="lat",
            hue=hue,
            palette=palette,
            s=100,
            ax=ax,
            zorder=3,
        )

        for r in df.iter_rows(named=True):
            ax.annotate(
                str(r["station_id"]),
                (r["lon"], r["lat"]),
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=12,
            )

        if hue is not None:
            ax.legend(loc="lower right")
        ax.set_title(title)

        return fig

    return (plot_stations_on_map_nl,)


@app.cell
def _(plot_stations_on_map_nl, stations_meta):
    plot_stations_on_map_nl(stations_meta, title="All Stations on Map")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Readings (% present) per station, clustered by missingness pattern
    """)


@app.cell
def _(feature_nonnull_pct, plt, sns, stations_meta):
    def _():
        hm = feature_nonnull_pct.join(
            stations_meta.select("station_id", "name"),
            on="station_id",
            how="left",
        ).sort("station_id")

        labels = [f"{s} {n}" for s, n in zip(hm["station_id"], hm["name"])]
        values = hm.drop("station_id", "name")

        g = sns.clustermap(
            values.to_numpy(),
            xticklabels=values.columns,
            yticklabels=labels,
            col_cluster=False,
            cmap="rocket",
            vmin=0,
            vmax=100,
            linewidths=0.3,
            linecolor="white",
            annot=True,
            fmt=".1f",
            annot_kws={"fontsize": 7},
            figsize=(15, 15),
            cbar_pos=(0.35, 0.92, 0.45, 0.02),
            cbar_kws={"orientation": "horizontal", "label": "% present"},
        )

        g.ax_heatmap.set_xlabel("feature")
        g.ax_heatmap.set_ylabel("station")
        g.ax_heatmap.tick_params(axis="x", rotation=90)
        g.ax_heatmap.tick_params(axis="y", rotation=0)
        g.figure.suptitle(
            "Readings (% present) per station, clustered by missingness pattern",
            y=0.98,
        )

        plt.show()

    _()


@app.cell(hide_code=True, expand_output=True)
def _(mo):
    mo.md(r"""
    ## Prepare data for machine learning
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Select a subset of measurement-fields and stations
    """)


@app.cell
def _(stations_with_missing_hours):
    features_ml = [
        "wind_dir_deg",
        "wind_speed_hourly_ms",
        "wind_speed_10min_ms",
        "wind_gust_max_ms",
        "temp_c",
        "dewpoint_c",
        "sunshine_h",
        "radiation_wm2",
        "precip_mm_h",
        "precip_duration_h",
        "rel_humidity_pct",
    ]
    station_ids_ml = [
        275,
        278,
        323,
        380,
        377,
        375,
        370,
        356,
        350,
        348,
        344,
        319,
        310,
        286,
        283,
        280,
        279,
        277,
        270,
        269,
        267,
        260,
        249,
        235,
        240,
        273,
        391,
        290,
        251,
        330,
    ]
    station_ids_ml = [
        s for s in station_ids_ml if s not in stations_with_missing_hours
    ]
    return features_ml, station_ids_ml


@app.cell
def _(
    feature_nonnull_pct,
    features_ml,
    pl,
    plt,
    sns,
    station_ids_ml,
    stations_meta,
):
    def _():
        hm = (
            feature_nonnull_pct.filter(
                pl.col("station_id").is_in(station_ids_ml)
            )
            .join(
                stations_meta.select("station_id", "name"),
                on="station_id",
                how="left",
            )
            .sort("station_id")
        )

        labels = [f"{n} {s}" for s, n in zip(hm["station_id"], hm["name"])]
        values = hm.select([c for c in features_ml if c in hm.columns])

        g = sns.clustermap(
            values.to_numpy(),
            xticklabels=values.columns,
            yticklabels=labels,
            col_cluster=False,
            cmap="rocket",
            vmin=0,
            vmax=100,
            linewidths=0.3,
            linecolor="white",
            annot=True,
            fmt=".1f",
            annot_kws={"fontsize": 7},
            figsize=(10, 10),
            cbar_pos=(0.35, 0.92, 0.45, 0.02),
            cbar_kws={"orientation": "horizontal", "label": "% present"},
        )

        g.ax_heatmap.set_xlabel("feature")
        g.ax_heatmap.set_ylabel("station")
        g.ax_heatmap.tick_params(axis="x", rotation=90)
        g.ax_heatmap.tick_params(axis="y", rotation=0)
        g.figure.suptitle(
            "Most complete readings (% present) per station for ML",
            y=0.98,
        )

        plt.show()

    _()


@app.cell(expand_output=True)
def _(pl, plot_stations_on_map_nl, station_ids_ml, stations_meta):
    plot_stations_on_map_nl(
        stations_meta.filter(pl.col("station_id").is_in(station_ids_ml)),
        title="Selected Stations Based on Readings Available",
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Create ML df
    """)


@app.cell
def _(df, dt_end, dt_start, features_ml, pl, station_ids_ml):
    df_ml = (
        df.filter(pl.col("station_id").is_in(station_ids_ml))
        .select(["station_id", "datetime"] + [c for c in features_ml])
        .filter(pl.col("datetime").is_between(dt_start, dt_end))
        .sort("station_id", "datetime")
        .with_columns(pl.col(features_ml).forward_fill().over("station_id"))
        .with_columns(
            # convert raw values units to physical units
            # 0.1 units -> whole units
            pl.col(
                "temp_c",
                "dewpoint_c",  # 0.1 °C -> °C
                "wind_speed_hourly_ms",
                "wind_speed_10min_ms",
                "wind_gust_max_ms",  # 0.1 m/s -> m/s
                "precip_duration_h",  # 0.1 h -> h
            )
            / 10,
            # -1 = trace (< 0.05) -> 0, otherwise 0.1 units -> whole units
            pl.col("precip_mm_h", "sunshine_h").replace(-1, 0) / 10,
            # J/cm² per hour -> mean W/m²
            radiation_wm2=pl.col("radiation_wm2") * 10_000 / 3600,
        )
    )

    df_ml


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Save to disk
    """)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()

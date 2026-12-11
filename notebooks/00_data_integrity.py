import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Data Integrity
    """)


@app.cell
def _():
    import marimo as mo

    import io
    import zipfile
    from pathlib import Path

    import numpy as np
    import polars as pl
    import matplotlib.pyplot as plt

    return Path, io, mo, pl, zipfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## load data

    **Source:** Column descriptions taken from hourly KNMI station data.

    | Column | Unit | Description |
    |:--|:--|:--|
    | `STN` | — | Station number |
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
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Read raw data and cache as parquet file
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
    ## Create a datetime column
    """)


@app.cell
def _(pl):
    df = pl.read_parquet("./data/knmi_data.parquet")

    df = df.with_columns(
        datetime=(
            pl.col("YYYYMMDD")
            .cast(pl.String)
            .str.strptime(pl.Date, "%Y%m%d")
            .cast(pl.Datetime)
            + pl.duration(hours=pl.col("HH"))
        ).dt.replace_time_zone("UTC")
    ).sort("STN", "datetime")
    return (df,)


@app.cell
def _(df):
    df


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Missing hours per station

    How many hours (entire rows) are missing per station over the whole duration?
    """)


@app.cell
def _(df, pl):
    hours_captured_per_station = (
        df.group_by("STN")
        .agg(
            start=pl.col("datetime").min(),
            end=pl.col("datetime").max(),
            num_hours_present=pl.len(),
        )
        .with_columns(
            num_hours_expected=(
                pl.col("end") - pl.col("start")
            ).dt.total_hours()
            + 1
        )
        .with_columns(
            num_hours_missing=pl.col("num_hours_expected")
            - pl.col("num_hours_present")
        )
        .with_columns(
            pct_hours_present=(
                pl.col("num_hours_present")
                / pl.col("num_hours_expected")
                * 100
            ).round(2)
        )
    )

    hours_captured_per_station


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Null sensor values per station

    How many sensor values (columns) are null per station over the whole duration?
    """)


@app.cell
def _(df, pl):
    META = ("STN", "YYYYMMDD", "HH", "datetime")
    value_cols = [c for c in df.columns if c not in META]

    df.group_by("STN").agg(
        [pl.col(c).is_null().sum().alias(c) for c in value_cols]
    ).sort("STN")


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()

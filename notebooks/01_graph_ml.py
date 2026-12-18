import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # ML
    """)


@app.cell
def _():
    import marimo as mo

    import pyproj  # (coordinate conversion latlong => x,y)
    import scipy as sp
    import numpy as np
    import polars as pl

    import seaborn as sns
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    import torch
    import ignite

    from ignite.engine import (
        Events,
        create_supervised_evaluator,
        create_supervised_trainer,
    )

    return LineCollection, mo, np, pl, plt, pyproj, sp


@app.cell
def _(pyproj):
    def latlon_to_xy(lat, lon):
        # lat/lon (WGS84, EPSG:4326) -> Dutch RD New (EPSG:28992), in metres
        to_rd = pyproj.Transformer.from_crs(
            "EPSG:4326", "EPSG:28992", always_xy=True
        )

        x_m, y_m = to_rd.transform(lon, lat)
        x_km, y_km = x_m / 1000, y_m / 1000

        return x_km, y_km

    return (latlon_to_xy,)


@app.cell
def _(np, pl):
    # weather data ==========
    weather_df = pl.read_parquet(
        "./data/processed/knmi_processed_timeseries.parquet"
    ).sort("station_id", "datetime")

    weather_df = weather_df.with_columns(
        precip_log1p=pl.col("precip_mm_h").log1p(),
        hour_sin=(2 * np.pi * pl.col("datetime").dt.hour() / 24).sin(),
        hour_cos=(2 * np.pi * pl.col("datetime").dt.hour() / 24).cos(),
        doy_sin=(
            2 * np.pi * pl.col("datetime").dt.ordinal_day() / 365.25
        ).sin(),
        doy_cos=(
            2 * np.pi * pl.col("datetime").dt.ordinal_day() / 365.25
        ).cos(),
    )

    FEATURES = [
        "temp_c",
        "dewpoint_c",
        "wind_u_ms",
        "wind_v_ms",
        "radiation_wm2",
        "precip_log1p",
        "hour_sin",
        "hour_cos",
        "doy_sin",
        "doy_cos",
    ]

    weather_df.select(FEATURES).null_count()
    return (weather_df,)


@app.cell
def _(latlon_to_xy, pl, weather_df):
    # station data ========
    stations_df = pl.read_csv("./data/meta/stations_meta.csv").sort(
        "station_id"
    )

    # keep only the stations that are in the weather data
    station_ids = weather_df["station_id"].unique().sort().to_list()
    stations_df = stations_df.filter(
        pl.col("station_id").is_in(station_ids)
    ).sort("station_id")

    x_km, y_km = latlon_to_xy(
        lat=stations_df["lat"].to_numpy(), lon=stations_df["lon"].to_numpy()
    )
    stations_df = stations_df.with_columns(
        x_km=pl.Series(x_km), y_km=pl.Series(y_km)
    )

    idx_to_station = dict(
        enumerate(sorted(stations_df["station_id"].to_list()))
    )
    station_to_idx = {sid: i for i, sid in idx_to_station.items()}

    idx_to_station
    return idx_to_station, stations_df


@app.cell
def _(LineCollection, pl, plt):
    def plot_stations_as_graph(
        stations_df: pl.DataFrame,
        edge_connections: None | list[tuple[int, int]],
        title,
        figsize,
    ):
        fig, ax = plt.subplots(figsize=figsize)

        segments = []
        if edge_connections is not None:
            for ei in edge_connections:
                src, tgt = ei[0], ei[1]
                src_details = stations_df.filter(pl.col("station_id") == src)
                x_src, y_src = (
                    src_details["x_km"].item(),
                    src_details["y_km"].item(),
                )
                tgt_details = stations_df.filter(pl.col("station_id") == tgt)
                x_tgt, y_tgt = (
                    tgt_details["x_km"].item(),
                    tgt_details["y_km"].item(),
                )

                segments.append([(x_src, y_src), (x_tgt, y_tgt)])
                ax.add_collection(
                    LineCollection(
                        segments, colors="#999999", linewidths=0.8, zorder=1
                    )
                )

        x = stations_df["x_km"].to_numpy()
        y = stations_df["y_km"].to_numpy()
        ax.scatter(
            x,
            y,
            s=60,
            c="C0",
            zorder=2,
        )

        for r in stations_df.iter_rows(named=True):
            ax.annotate(
                f"{r['station_id']}",
                # f"{r['station_id']}\n{r['name']}",
                (r["x_km"], r["y_km"]),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=8,
            )

        ax.set_aspect("equal")
        ax.set_xlabel("x (km, east)")
        ax.set_ylabel("y (km, north)")
        ax.set_title(f"{title} ({len(edge_connections)} edges)")

        return fig

    return (plot_stations_as_graph,)


@app.cell(expand_output=True)
def _(idx_to_station, np, plot_stations_as_graph, sp, stations_df):
    def create_edges(xy, method, max_km=100):
        edges = []
        dist = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)

        if method == "delaunay":
            for a, b, c in sp.spatial.Delaunay(xy).simplices:
                for i, j in [(a, b), (b, c), (a, c)]:
                    if dist[i, j] <= max_km:
                        edges.append((int(i), int(j)))
                        edges.append((int(j), int(i)))

            return sorted(set(edges))
        else:
            raise ValueError("Unsupported method.")

    edges = create_edges(
        xy=stations_df.select("x_km", "y_km").to_numpy(),
        method="delaunay",
        max_km=100,
    )

    plot_stations_as_graph(
        stations_df=stations_df,
        edge_connections=[
            (idx_to_station[s], idx_to_station[t]) for s, t in edges
        ],
        title="Edges",
        figsize=(10, 10),
    )


if __name__ == "__main__":
    app.run()

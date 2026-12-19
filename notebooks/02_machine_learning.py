import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Machine Learning
    """)


@app.cell
def _():
    import marimo as mo
    import datetime

    import pyproj  # (for coordinate conversion latlong => x,y)
    import scipy as sp
    import numpy as np
    import polars as pl

    import seaborn as sns
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    import torch
    import ignite
    import torch_geometric

    from ignite.engine import (
        Events,
        create_supervised_evaluator,
        create_supervised_trainer,
    )

    SEED = 99
    return (
        LineCollection,
        SEED,
        datetime,
        mo,
        np,
        pl,
        plt,
        pyproj,
        sns,
        sp,
        torch,
        torch_geometric,
    )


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
        day_sin=(
            2 * np.pi * pl.col("datetime").dt.ordinal_day() / 365.25
        ).sin(),
        day_cos=(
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
        "day_sin",
        "day_cos",
    ]

    idx_to_feature = dict(enumerate(FEATURES))
    feature_to_idx = {sid: i for i, sid in idx_to_feature.items()}

    weather_df.select(FEATURES).null_count()
    return feature_to_idx, idx_to_feature, weather_df


@app.cell
def _(latlon_to_xy, pl, weather_df):
    # station data ========
    stations_df = pl.read_csv("./data/meta/stations_meta.csv").sort(
        "station_id"
    )

    # keep only the stations that are in the weather data
    stations_df = stations_df.filter(
        pl.col("station_id").is_in(
            weather_df["station_id"].unique().sort().to_list()
        )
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
    return idx_to_station, station_to_idx, stations_df


@app.cell
def _(stations_df, weather_df):
    assert (
        stations_df["station_id"].to_list()
        == weather_df["station_id"].unique().sort().to_list()
    ), "station mismatch between weather data and metadata"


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
        n_edges = len(edge_connections) if edge_connections else 0
        ax.set_title(f"{title} ({n_edges} edges)")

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
    return (edges,)


@app.cell
def _(pl, plt):
    def plot_station_features_df(
        df, station_id, features, start=None, end=None
    ):
        d = df.filter(pl.col("station_id") == station_id).sort("datetime")
        if start is not None and end is not None:
            d = d.filter(
                pl.col("datetime").is_between(start, end, closed="left")
            )

        fig, axes = plt.subplots(
            len(features), 1, figsize=(14, 1 * len(features)), sharex=True
        )
        t = d["datetime"].to_numpy()

        for ax, f in zip(axes, features):
            ax.plot(t, d[f].to_numpy(), lw=0.4)
            ax.set_ylabel(f, rotation=0, ha="right", va="center", fontsize=9)

        if start is not None and end is not None:
            title_dates = f"{start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M} UTC"
        else:
            title_dates = f"{d['datetime'].min():%Y-%m-%d} to {d['datetime'].max():%Y-%m-%d} (full period)"

        fig.suptitle(
            f"Station {station_id} (all features in respective physical units)\n{title_dates}",
            y=1.0,
        )
        plt.tight_layout()
        plt.show()

    return (plot_station_features_df,)


@app.cell
def _(feature_to_idx, plot_station_features_df, weather_df):
    plot_station_features_df(
        df=weather_df, station_id=235, features=list(feature_to_idx)
    )


@app.cell
def _(datetime, feature_to_idx, plot_station_features_df, weather_df):
    plot_station_features_df(
        df=weather_df,
        station_id=235,
        features=list(feature_to_idx),
        start=datetime.datetime(2016, 1, 1, tzinfo=datetime.UTC),
        end=datetime.datetime(2016, 12, 31, tzinfo=datetime.UTC),
    )


@app.cell
def _(weather_df):
    weather_df["datetime"].min(), weather_df["datetime"].max()


@app.cell
def _(datetime, pl, weather_df):
    SPLITS = {
        "train": (
            datetime.datetime(2001, 1, 1, tzinfo=datetime.timezone.utc),
            datetime.datetime(2022, 1, 1, tzinfo=datetime.timezone.utc),
        ),
        "val": (
            datetime.datetime(2022, 1, 1, tzinfo=datetime.timezone.utc),
            datetime.datetime(2023, 1, 1, tzinfo=datetime.timezone.utc),
        ),
        "test": (
            datetime.datetime(2023, 1, 1, tzinfo=datetime.timezone.utc),
            datetime.datetime(2025, 1, 1, tzinfo=datetime.timezone.utc),
        ),
    }

    train_df = weather_df.filter(
        pl.col("datetime").is_between(*SPLITS["train"], closed="left")
    )
    val_df = weather_df.filter(
        pl.col("datetime").is_between(*SPLITS["val"], closed="left")
    )
    test_df = weather_df.filter(
        pl.col("datetime").is_between(*SPLITS["test"], closed="left")
    )
    return test_df, train_df, val_df


@app.cell
def _(np):
    class FeatureScaler:
        def __init__(self, feature_idx: list[int]):
            self.feature_idx = feature_idx
            self.mean_ = None
            self.std_ = None

        def fit(self, arr: np.ndarray):
            n_features = arr.shape[-1]

            self.mean_ = np.zeros(n_features, dtype=np.float32)
            self.std_ = np.ones(n_features, dtype=np.float32)

            sub = arr[:, :, self.feature_idx]
            self.mean_[self.feature_idx] = sub.mean(axis=(0, 1))

            std = sub.std(axis=(0, 1))
            self.std_[self.feature_idx] = np.where(std > 0, std, 1.0)

            return self

        def transform(self, arr: np.ndarray) -> np.ndarray:
            self._check_fitted()
            return ((arr - self.mean_) / self.std_).astype(np.float32)

        def fit_transform(self, arr: np.ndarray) -> np.ndarray:
            return self.fit(arr).transform(arr)

        def inverse_transform(self, arr: np.ndarray) -> np.ndarray:
            self._check_fitted()
            return arr * self.std_ + self.mean_

        def _check_fitted(self):
            if self.mean_ is None:
                raise RuntimeError(
                    "Scaler not fitted. Call fit() on the training array first."
                )

    return (FeatureScaler,)


@app.cell
def _(feature_to_idx, np, pl, station_to_idx, test_df, train_df, val_df):
    def create_arr_from_df(df, station_ids: list[int], features: list[str]):
        arr = []
        for s in station_ids:
            d = (
                df.filter(pl.col("station_id") == s)
                .sort("datetime")
                .select(features)
            )
            arr.append(d.to_numpy())

        arr = np.stack(arr).astype(np.float32)

        return arr

    train_arr = create_arr_from_df(
        df=train_df,
        station_ids=list(station_to_idx),
        features=list(feature_to_idx),
    )
    val_arr = create_arr_from_df(
        df=val_df,
        station_ids=list(station_to_idx),
        features=list(feature_to_idx),
    )
    test_arr = create_arr_from_df(
        df=test_df,
        station_ids=list(station_to_idx),
        features=list(feature_to_idx),
    )
    return test_arr, train_arr, val_arr


@app.cell
def _(idx_to_feature):
    # normalise data
    feature_idx_to_normalise = [
        i
        for i, f in idx_to_feature.items()
        if f not in ["day_cos", "day_sin", "hour_cos", "hour_sin"]
    ]
    return (feature_idx_to_normalise,)


@app.cell
def _(FeatureScaler, feature_idx_to_normalise, test_arr, train_arr, val_arr):
    scaler = FeatureScaler(feature_idx_to_normalise)

    train_arr_scaled = scaler.fit_transform(arr=train_arr)
    val_arr_scaled = scaler.transform(arr=val_arr)
    test_arr_scaled = scaler.transform(arr=test_arr)
    return scaler, test_arr_scaled, train_arr_scaled, val_arr_scaled


@app.cell
def _(torch):
    class WeatherDataset(torch.utils.data.Dataset):
        def __init__(
            self, arr, history_len, forecast_len, output_idx, scaler_std
        ):

            self.x = torch.from_numpy(arr)
            self.history_len = history_len
            self.forecast_len = forecast_len
            self.output_idx = output_idx
            self.scaler_std = float(scaler_std[output_idx])

            self.n = self.x.shape[1] - self.history_len - self.forecast_len + 1

        def __len__(self):
            return self.n

        def __getitem__(self, idx):
            t_start = idx
            t_end = t_start + self.history_len + self.forecast_len

            row = self.x[:, t_start:t_end, :]

            x = row[:, : self.history_len, :]

            y_t = row[:, self.history_len - 1, self.output_idx]
            y_tn = row[:, -1, self.output_idx]
            y = (y_tn - y_t) * self.scaler_std

            return x, y

    return (WeatherDataset,)


@app.cell
def _(
    WeatherDataset,
    feature_to_idx,
    scaler,
    test_arr_scaled,
    train_arr_scaled,
    val_arr_scaled,
):
    HISTORY_HOURS = 6
    FORECAST_HOURS = 3

    train_dataset = WeatherDataset(
        arr=train_arr_scaled,
        history_len=HISTORY_HOURS,
        forecast_len=FORECAST_HOURS,
        output_idx=feature_to_idx["temp_c"],
        scaler_std=scaler.std_,
    )

    val_dataset = WeatherDataset(
        arr=val_arr_scaled,
        history_len=HISTORY_HOURS,
        forecast_len=FORECAST_HOURS,
        output_idx=feature_to_idx["temp_c"],
        scaler_std=scaler.std_,
    )

    test_dataset = WeatherDataset(
        arr=test_arr_scaled,
        history_len=HISTORY_HOURS,
        forecast_len=FORECAST_HOURS,
        output_idx=feature_to_idx["temp_c"],
        scaler_std=scaler.std_,
    )
    return test_dataset, train_dataset, val_dataset


@app.cell
def _(train_dataset):
    train_dataset[0][0].shape, train_dataset[0][1].shape


@app.cell
def _(
    feature_to_idx,
    pl,
    plt,
    sns,
    test_arr_scaled,
    train_arr_scaled,
    val_arr_scaled,
):
    def _():
        rows = []
        for name, a in [
            ("train", train_arr_scaled),
            ("val", val_arr_scaled),
            ("test", test_arr_scaled),
        ]:
            for f, i in feature_to_idx.items():
                rows.append(
                    {
                        "split": name,
                        "feature": f,
                        "mean": float(a[..., i].mean()),
                        "std": float(a[..., i].std()),
                        "min": float(a[..., i].min()),
                        "max": float(a[..., i].max()),
                    }
                )

        stats = pl.DataFrame(rows).unpivot(
            index=["split", "feature"],
            on=["mean", "std"],
            variable_name="stat",
            value_name="value",
        )

        fig, axes = plt.subplots(
            1, 2, figsize=(14, 4), sharex=True, constrained_layout=True
        )
        for ax, stat, ref in zip(axes, ["mean", "std"], [0, 1]):
            sns.barplot(
                data=stats.filter(pl.col("stat") == stat).to_pandas(),
                x="feature",
                y="value",
                hue="split",
                order=list(feature_to_idx),
                hue_order=["train", "val", "test"],
                ax=ax,
            )
            ax.axhline(ref, color="grey", ls="--", lw=0.8)
            ax.set(title=f"{stat} of scaled features", xlabel="", ylabel=stat)
            ax.tick_params(axis="x", rotation=45)

        plt.suptitle("Scaled Features")

        return fig

    _()


@app.cell
def _(SEED, test_dataset, torch, train_dataset, val_dataset):
    g = torch.Generator().manual_seed(SEED)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=256, shuffle=True, generator=g
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=256, shuffle=False
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=256, shuffle=False
    )
    return (train_loader,)


@app.cell
def _(edges, torch):
    edge_index = torch.tensor(edges, dtype=torch.long).T.contiguous()
    edge_index
    return (edge_index,)


@app.cell
def _(train_loader):
    x, y = next(iter(train_loader))

    x = x.reshape(x.shape[0], x.shape[1], -1)
    return x, y


@app.cell
def _(x):
    x[0, ...].shape


@app.cell
def _(edge_index, torch_geometric, x, y):
    data = torch_geometric.data.Data(x=x[0,...], edge_index=edge_index, y=y[0])
    return (data,)


@app.cell
def _(data):
    data.validate(raise_on_error=True)


@app.cell
def _(data):
    print(data.keys())

    print(data["x"].shape)
    for key, item in data:
        print(f"{key} found in data")
    "edge_attr" in data

    print(data.num_nodes)
    print(data.num_edges)
    print(data.num_node_features)
    print(data.has_isolated_nodes())
    print(data.has_self_loops())
    print(data.is_directed())


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()

"""Unit V additions: (1) regional Parquet data lake processed with PySpark,
(2) FastAI + PyTorch multimodal yield model (satellite tile + tabular weather).

Every heavy library is optional; the script prints what it skipped."""
import os
import numpy as np
import pandas as pd

import synth_data as sd

LAKE = "outputs/parquet_lake"
OUT = "outputs"


# ---------------------------------------------------------------- Parquet + Spark
def build_lake(seed=47, rows_per_region=500):
    rng = np.random.default_rng(seed)
    frames = []
    for region in sd.REGIONS:
        frames.append(pd.DataFrame({
            "region": region,
            "season": rng.choice([2022, 2023, 2024], rows_per_region),
            "zone_id": [f"{region[0]}{i % 25:02d}" for i in range(rows_per_region)],
            "crop": rng.choice(["rice", "wheat", "maize", "cotton"], rows_per_region),
            "ndvi_mean": rng.uniform(0.3, 0.9, rows_per_region),
            "rain_mm": rng.uniform(200, 1200, rows_per_region),
            "yield_t_ha": rng.uniform(1.5, 7.5, rows_per_region),
        }))
    df = pd.concat(frames, ignore_index=True)
    try:
        df.to_parquet(LAKE, partition_cols=["region"], engine="pyarrow", index=False)
        print(f"Parquet lake written to {LAKE}/ (partitioned by region)")
        return True
    except ImportError:
        print("pyarrow missing -> pip install pyarrow  (Parquet lake not written)")
        return False


def spark_job():
    try:
        from pyspark.sql import SparkSession, Window, functions as F
    except ImportError:
        print("pyspark missing -> pip install pyspark (needs Java 17/21)")
        return
    spark = SparkSession.builder.master("local[2]").appName("farm_lake").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    lake = spark.read.parquet(LAKE)                     # partition column 'region' is recovered
    print("Lake schema:"); lake.printSchema()
    summary = (lake.groupBy("region", "crop")
                    .agg(F.avg("yield_t_ha").alias("avg_yield"),
                         F.avg("ndvi_mean").alias("avg_ndvi"),
                         F.count("*").alias("n"))
                    .withColumn("rank_in_region",
                                F.rank().over(Window.partitionBy("region").orderBy(F.desc("avg_yield")))))
    summary.filter("rank_in_region = 1").orderBy("region").show()
    summary.explain()                                    # Catalyst physical plan
    spark.stop()


# ---------------------------------------------------------------- Multimodal DL
def make_multimodal(n=1500, c=4, h=16, w=16, n_tab=6, seed=47):
    """Satellite tiles (R,G,B,NIR) + tabular weather -> yield. Simulated data."""
    rng = np.random.default_rng(seed)
    veg = rng.uniform(0.2, 0.9, n)                      # latent vegetation vigour
    tiles = rng.normal(0.3, 0.05, (n, c, h, w)).astype("float32")
    tiles[:, 3] += (veg[:, None, None] * 0.6).astype("float32")      # NIR rises with vigour
    tab = rng.normal(0, 1, (n, n_tab)).astype("float32")             # temp, rain, rh, rad, wind, gdd
    y = (2 + 4 * veg + 0.6 * tab[:, 1] - 0.3 * tab[:, 0] ** 2 + rng.normal(0, 0.2, n)).astype("float32")
    return tiles, tab, y


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def train_multimodal(epochs=12):
    tiles, tab, y = make_multimodal()
    n = len(y); cut = int(0.8 * n)
    flat = np.concatenate([tiles.reshape(n, -1), tab], axis=1)       # [image | tabular]
    Xtr, Xva, ytr, yva = flat[:cut], flat[cut:], y[:cut], y[cut:]

    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import TensorDataset
    except ImportError:
        print("PyTorch missing -> using scikit-learn MLP fallback")
        from sklearn.neural_network import MLPRegressor
        m = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=300, random_state=47).fit(Xtr, ytr)
        print(f"MLP fallback (not multimodal CNN) validation R2 = {r2(yva, m.predict(Xva)):.3f}")
        return

    C, H, W = tiles.shape[1:]
    n_img = C * H * W

    class MultiModalNet(nn.Module):
        """CNN branch for the satellite tile + MLP branch for weather, fused by concatenation."""
        def __init__(self, n_tab=tab.shape[1]):
            super().__init__()
            self.cnn = nn.Sequential(nn.Conv2d(C, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                     nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
                                     nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.tab = nn.Sequential(nn.Linear(n_tab, 32), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

        def forward(self, x):                            # x = [flattened tile | weather features]
            img = x[:, :n_img].reshape(-1, C, H, W)
            return self.head(torch.cat([self.cnn(img), self.tab(x[:, n_img:])], dim=1)).squeeze(1)

    Xtr_t, Xva_t = torch.from_numpy(Xtr), torch.from_numpy(Xva)
    ytr_t, yva_t = torch.from_numpy(ytr), torch.from_numpy(yva)
    model = MultiModalNet()

    try:
        from fastai.data.core import DataLoaders
        from fastai.learner import Learner
        from fastai.losses import MSELossFlat
        import fastai.callback.schedule                  # adds Learner.fit_one_cycle
        dls = DataLoaders.from_dsets(TensorDataset(Xtr_t, ytr_t), TensorDataset(Xva_t, yva_t),
                                     bs=64, device="cpu")
        learn = Learner(dls, model, loss_func=MSELossFlat())
        learn.fit_one_cycle(epochs, 3e-3)
        preds, _ = learn.get_preds()
        print(f"FastAI + PyTorch multimodal model validation R2 = {r2(yva, preds.numpy().ravel()):.3f}")
    except ImportError:
        print("fastai missing -> plain PyTorch training loop (pip install fastai)")
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        for ep in range(epochs):
            model.train()
            for i in torch.randperm(len(ytr_t)).split(64):
                opt.zero_grad()
                loss = nn.functional.mse_loss(model(Xtr_t[i]), ytr_t[i])
                loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            p = model(Xva_t).numpy()
        print(f"PyTorch multimodal model validation R2 = {r2(yva, p):.3f}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if build_lake():
        spark_job()
    train_multimodal()

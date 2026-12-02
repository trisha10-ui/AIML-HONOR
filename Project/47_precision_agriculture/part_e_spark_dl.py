"""Part E (Unit V): PySpark (RDD + DataFrame + Catalyst plan), packaged audit
module (.whl) and a neural network (PyTorch, with a scikit-learn fallback).

Needs Java 17 or 21 for PySpark. Each step is wrapped so that a missing
library gives a clear message instead of stopping the whole project."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import farm_audit
from farm_model import BASE, FarmModel


def run_spark():
    from operator import add

    from pyspark.sql import SparkSession, Window
    from pyspark.sql import functions as F

    spark = (SparkSession.builder.master("local[2]").appName("farm47")
             .config("spark.ui.enabled", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    sdf = spark.read.csv(str(BASE / "crop_yield.csv"), header=True, inferSchema=True)
    print("Audit before cleaning:", farm_audit.audit_spark(sdf))

    sdf = (sdf.withColumn("Crop", F.trim("Crop")).withColumn("State", F.trim("State"))
              .filter((F.col("Yield") > 0) & (F.col("Crop") != "Coconut")))

    # DataFrame API: best crop (highest average yield) in each state, with a Window
    state_crop = sdf.groupBy("State", "Crop").agg(F.avg("Yield").alias("avg_yield"))
    w = Window.partitionBy("State").orderBy(F.desc("avg_yield"))
    top = state_crop.withColumn("rank", F.row_number().over(w)).filter("rank = 1")
    print("\nBest crop per state (first 5):")
    top.orderBy("State").show(5, truncate=False)

    # RDD API: total production per state with map + reduceByKey
    totals = (sdf.rdd.map(lambda r: (r["State"], float(r["Production"] or 0)))
                 .reduceByKey(add).takeOrdered(3, key=lambda kv: -kv[1]))
    print("Top 3 states by total production (RDD):", [(s, round(v)) for s, v in totals])

    print("\nCatalyst physical plan:")
    top.explain()
    spark.stop()


def make_arrays(f):
    prep = ColumnTransformer([
        ("num", StandardScaler(), f.NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), f.CAT)])
    X = f.data[f.NUM + f.CAT]
    y = np.log(f.data["yield_t_ha"]).to_numpy()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    return (prep.fit_transform(X_tr).astype("float32"),
            prep.transform(X_te).astype("float32"),
            y_tr.astype("float32"), y_te.astype("float32"))


def train_torch(Xtr, Xte, ytr, yte, epochs=30):
    import torch
    from torch import nn

    torch.manual_seed(42)
    Xtr, Xte, ytr = map(torch.tensor, (Xtr, Xte, ytr))
    model = nn.Sequential(nn.Linear(Xtr.shape[1], 64), nn.ReLU(),
                          nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    for _ in range(epochs):
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]).squeeze(1), ytr[idx])
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = model(Xte).squeeze(1).numpy()
    return round(r2_score(yte, pred), 3)


def train_fallback(Xtr, Xte, ytr, yte):
    from sklearn.neural_network import MLPRegressor
    mlp = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=60, random_state=42)
    mlp.fit(Xtr, ytr)
    return round(r2_score(yte, mlp.predict(Xte)), 3)


def run_deep_learning():
    f = FarmModel(BASE / "crop_yield.csv")
    f.load()
    f.clean()
    f.add_region()
    arrays = make_arrays(f)
    try:
        print("PyTorch neural network, test R2 (log yield):", train_torch(*arrays))
    except ImportError:
        print("PyTorch not installed -> using scikit-learn MLP instead.")
        print("MLP neural network, test R2 (log yield):", train_fallback(*arrays))


if __name__ == "__main__":
    print("farm_audit version:", farm_audit.__version__)
    try:
        run_spark()
    except ImportError:
        print("PySpark not installed (pip install pyspark, needs Java 17/21).")
    except Exception as e:                      # e.g. Java missing
        print("Spark step skipped:", type(e).__name__, "-", str(e)[:150])
    run_deep_learning()

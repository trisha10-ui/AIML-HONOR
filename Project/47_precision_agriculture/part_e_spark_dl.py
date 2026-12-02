"""Part E (Unit V): PySpark (RDD + DataFrame + Catalyst plan), packaged audit
module (.whl) and a neural network (PyTorch, with a scikit-learn fallback).

Needs Java 17 or 21 (64-bit) for PySpark. If Spark cannot start (for example
the JVM runs out of memory on a small laptop), the same three tasks are run
with pandas so the report still has real output, and the failure is shown
clearly instead of being hidden."""
import os
import sys

# --- Must run BEFORE any Spark import -------------------------------------
# Use the same Python for Spark workers and driver (avoids Windows mismatches).
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
# A large -Xmx/-Xms in JAVA_TOOL_OPTIONS is a common cause of
# "insufficient memory for the Java Runtime Environment". Drop it for this run only.
_jto = os.environ.get("JAVA_TOOL_OPTIONS", "")
if "-Xm" in _jto:
    print("Note: ignoring JAVA_TOOL_OPTIONS for this run:", _jto)
    os.environ.pop("JAVA_TOOL_OPTIONS", None)
# ---------------------------------------------------------------------------

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import farm_audit
from farm_model import BASE, FarmModel

# True  = print the (short, formatted) Catalyst physical plan in the output.
# False = leave the plan out of the output completely.
SHOW_PLAN = True

def run_spark():
    from operator import add

    from pyspark.sql import SparkSession, Window
    from pyspark.sql import functions as F

    # Low-memory settings: one core, 1 GB driver, few shuffle partitions,
    # serial GC and a small thread stack so the JVM needs less native memory.
    spark = (SparkSession.builder.master("local[1]").appName("farm47")
             .config("spark.driver.memory", "1g")
             .config("spark.driver.extraJavaOptions", "-XX:+UseSerialGC -Xss512k")
             .config("spark.sql.shuffle.partitions", "4")
             .config("spark.default.parallelism", "2")
             .config("spark.driver.bindAddress", "127.0.0.1")
             .config("spark.driver.host", "127.0.0.1")
             .config("spark.ui.enabled", "false")
             .getOrCreate())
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

    if SHOW_PLAN:
        print("\nCatalyst physical plan:")
        top.explain(mode="formatted")
    spark.stop()

def run_pandas_fallback():
    """Same three tasks as run_spark(), done with pandas."""
    df = pd.read_csv(BASE / "crop_yield.csv")
    df["Crop"] = df["Crop"].str.strip()
    df["State"] = df["State"].str.strip()
    df = df[(df["Yield"] > 0) & (df["Crop"] != "Coconut")]

    # Best crop per state (same as the DataFrame + Window part)
    state_crop = df.groupby(["State", "Crop"], as_index=False)["Yield"].mean()
    state_crop = state_crop.rename(columns={"Yield": "avg_yield"})
    top = (state_crop.sort_values(["State", "avg_yield"], ascending=[True, False])
                     .groupby("State").head(1).reset_index(drop=True))
    print("\n[pandas] Best crop per state (first 5):")
    print(top.head(5).to_string(index=False))

    # Total production per state (same as the RDD reduceByKey part)
    totals = (df.assign(Production=df["Production"].fillna(0))
                .groupby("State")["Production"].sum().nlargest(3))
    print("[pandas] Top 3 states by total production:",
          [(s, round(v)) for s, v in totals.items()])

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
    spark_ok = False
    try:
        run_spark()
        spark_ok = True
    except ImportError:
        print("PySpark not installed (pip install pyspark, needs Java 17/21).")
    except Exception as e:                      # e.g. Java missing or JVM crashed
        print("Spark step FAILED:", type(e).__name__, "-", str(e)[:150])
        print("Check: java -version (64-bit 17/21), free RAM, Python 3.11/3.12.")

    if not spark_ok:
        print("\n*** Spark did not run. Showing the same results using pandas. ***")
        try:
            run_pandas_fallback()
        except Exception as e:
            print("pandas fallback also failed:", type(e).__name__, "-", str(e)[:150])

    run_deep_learning()

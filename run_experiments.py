#!/usr/bin/env python3
"""
Corrected evaluation protocol for the anomaly-detection paper.

What I changed compared with my thesis notebook
----------------------------------------------
1. NO label-based tuning. Hyper-parameters are fixed rules (no grid search on labels).
2. NO oracle contamination. Detectors output continuous scores. Primary metrics are threshold-free (ROC-AUC, PR-AUC / average precision). F1 is reported under two label-free policies: an alarm budget (flag top 5 %) and, clearly marked as an ORACLE UPPER BOUND, top-k with k = true number of anomalies.
3. Train / test separation for every dataset. Preprocessing is fitted on train only.
4. Repeated random splits (default 10 seeds) -> mean, std, 95 % CI.
5. Sensor dataset: real series, but anomalies are INJECTED into the held-out chronological 20 % (spikes, stuck-at, drift), so ground truth is independent of any detector and of the IQR rule.
6. Extra baselines: kNN distance, PCA reconstruction error. DBSCAN is given a continuous score (distance to nearest core point).
7. Label-free structural diagnostics (candidate ingredients of a new UDI).

Folder layout
    data/sensor-fault-detection.csv      (sep=';', columns Timestamp;SensorId;Value)
    data/Faults.csv                      (Steel Plates, tab-separated, no header)
    data/secom.data, data/secom_labels.data
    data/ECG5000_TRAIN.txt, data/ECG5000_TEST.txt
    data/extra/*.mat or *.npz            (optional; each with arrays X and y, y=1 anomaly)

Run:
    python run_experiments.py --data data --out results --seeds 10
    python run_experiments.py --data data --out results --seeds 2 --quick   # I'll call it my smoke test
"""
import argparse
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import spearmanr, t as student_t
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (adjusted_rand_score, average_precision_score,
                             f1_score, precision_score, recall_score,
                             roc_auc_score, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

warnings.filterwarnings("ignore")

STEEL_FEATURES = [
    'X_Minimum', 'X_Maximum', 'Y_Minimum', 'Y_Maximum', 'Pixels_Areas',
    'X_Perimeter', 'Y_Perimeter', 'Sum_of_Luminosity', 'Minimum_of_Luminosity',
    'Maximum_of_Luminosity', 'Length_of_Conveyer', 'TypeOfSteel_A300',
    'TypeOfSteel_A400', 'Steel_Plate_Thickness', 'Edges_Index', 'Empty_Index',
    'Square_Index', 'Outside_X_Index', 'Edges_X_Index', 'Edges_Y_Index',
    'Outside_Global_Index', 'LogOfAreas', 'Log_X_Index', 'Log_Y_Index',
    'Orientation_Index', 'Luminosity_Index', 'SigmoidOfAreas']
STEEL_LABELS = ['Pastry', 'Z_Scratch', 'K_Scatch', 'Stains',
                'Dirtiness', 'Bumps', 'Other_Faults']

DETECTORS = ["LOF", "IsolationForest", "DBSCAN", "kNN", "PCA-recon"]


#  loaders
def load_steel(d, normal=("Bumps", "K_Scatch", "Other_Faults"), anom=("Dirtiness", "Stains")):
    """Steel Plates has NO normal plates: every row has exactly one fault flag.
    External (detector-independent) labels: rare fault classes = anomalies,
    large fault classes = 'normal' background. Other classes are dropped.
    Class choice is a modelling decision -> configurable I will state it in the paper."""
    df = pd.read_csv(d / "Faults.csv", sep="\t", engine="python", header=None)
    df.columns = STEEL_FEATURES + STEEL_LABELS
    print("  Steel class counts:", df[STEEL_LABELS].sum().astype(int).to_dict())
    is_anom = df[list(anom)].sum(axis=1) >= 1
    is_norm = df[list(normal)].sum(axis=1) >= 1
    keep = (is_anom | is_norm).values
    y = is_anom.astype(int).values[keep]
    return df.loc[keep, STEEL_FEATURES].values.astype(float), y


def load_secom(d):
    X = pd.read_csv(d / "secom.data", sep=" ", header=None).values.astype(float)
    lab = pd.read_csv(d / "secom_labels.data", sep=" ", header=None,
                      names=["label", "timestamp"])
    return X, (lab["label"].values == 1).astype(int)


def load_ecg(d):
    tr = pd.read_csv(d / "ECG5000_TRAIN.txt", header=None, sep=r"\s+")
    te = pd.read_csv(d / "ECG5000_TEST.txt", header=None, sep=r"\s+")
    df = pd.concat([tr, te], ignore_index=True)
    y = (df.iloc[:, 0].astype(int).values != 1).astype(int)       # class 1 = normal
    return df.iloc[:, 1:].values.astype(float), y


def load_extra(d):
    out = {}
    for f in sorted(d.glob("*")):
        try:
            if f.suffix == ".mat":
                m = loadmat(f)
                X, y = m["X"].astype(float), m["y"].ravel().astype(int)
            elif f.suffix == ".npz":
                m = np.load(f)
                X, y = m["X"].astype(float), m["y"].ravel().astype(int)
            else:
                continue
            out[f.stem] = (X, y)
        except Exception as e:
            print(f"[skip extra] {f.name}: {e}")
    return out


def subsample_anomalies(X, y, rate, rng):
    """Optionally reduce anomaly prevalence (e.g. ECG5000 from 42 % to 5 %)."""
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    n_pos = int(round(rate * len(neg) / (1 - rate)))
    if n_pos >= len(pos):
        return X, y
    keep = np.concatenate([neg, rng.choice(pos, n_pos, replace=False)])
    keep.sort()
    return X[keep], y[keep]


# sensor: injected ground truth
def sensor_split(d, seed, window=10, anomaly_budget=0.03):
    """Chronological 80/20. Faults are injected only into the 20 % test part."""
    df = pd.read_csv(d / "sensor-fault-detection.csv", sep=";")
    v = df["Value"].astype(float).values.copy()
    n = len(v)
    n_tr = int(0.8 * n)
    rng = np.random.default_rng(seed)
    med = np.median(v[:n_tr])
    sigma = 1.4826 * np.median(np.abs(v[:n_tr] - med)) or v[:n_tr].std()
    y = np.zeros(n, dtype=int)
    budget = int(anomaly_budget * (n - n_tr))
    # spikes (~40 %), stuck-at (~30 %), drift (~30 %)
    n_spike, n_stuck, n_drift = int(.4 * budget), int(.3 * budget), int(.3 * budget)
    for _ in range(n_spike):
        i = rng.integers(n_tr + window, n - 1)
        v[i] += rng.choice([-1, 1]) * rng.uniform(4, 10) * sigma
        y[i] = 1
    for L, count, kind in ((20, max(1, n_stuck // 20), "stuck"),
                           (50, max(1, n_drift // 50), "drift")):
        for _ in range(count):
            s = rng.integers(n_tr + window, n - L - 1)
            if kind == "stuck":
                v[s:s + L] = v[s]
            else:
                v[s:s + L] += np.linspace(0, rng.uniform(3, 6) * sigma, L)
            y[s:s + L] = 1
    s = pd.Series(v)
    feats = pd.DataFrame({
        "value": s,
        "roll_mean": s.rolling(window, min_periods=1).mean(),
        "roll_std": s.rolling(window, min_periods=1).std().fillna(0),
        "abs_diff": s.diff().abs().fillna(0),
    }).values
    return feats[:n_tr], feats[n_tr:], y[n_tr:]


# preprocessing
def make_prep(use_pca):
    """High-dimensional data (SECOM): median-impute, STANDARDISE every column, then PCA 95 %.
    (RobustScaler cannot be used here: columns with IQR = 0 stay unscaled, one huge-valued
    column then dominates the variance and PCA collapses to a single component.)
    Other datasets: median-impute + RobustScaler."""
    if use_pca:
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             PCA(n_components=0.95, svd_solver="full", random_state=0))
    return make_pipeline(SimpleImputer(strategy="median"), RobustScaler())


# detectors
def score_all(Xtr, Xte, seed):
    """Return {detector: (scores_on_test, seconds)}. Higher = more anomalous.
    Hyper-parameters are fixed rules; labels are never used."""
    k = int(np.clip(round(np.sqrt(len(Xtr))), 5, 50))
    out = {}

    t = time.time()
    lof = LocalOutlierFactor(n_neighbors=k, novelty=True).fit(Xtr)
    out["LOF"] = (-lof.score_samples(Xte), time.time() - t)

    t = time.time()
    iso = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(Xtr)
    out["IsolationForest"] = (-iso.score_samples(Xte), time.time() - t)

    t = time.time()
    nn = NearestNeighbors(n_neighbors=k).fit(Xtr)
    knn_te = nn.kneighbors(Xte)[0][:, -1]
    out["kNN"] = (knn_te, time.time() - t)

    t = time.time()
    p = PCA(n_components=min(0.95, 0.999), svd_solver="full").fit(Xtr)
    rec = p.inverse_transform(p.transform(Xte))
    out["PCA-recon"] = (np.linalg.norm(Xte - rec, axis=1), time.time() - t)

    # DBSCAN: eps from the 90th percentile of the training 10-NN distance (label-free).
    t = time.time()
    ms = 10
    nn10 = NearestNeighbors(n_neighbors=ms + 1).fit(Xtr)
    eps = np.quantile(nn10.kneighbors(Xtr)[0][:, -1], 0.90)
    db = DBSCAN(eps=max(eps, 1e-8), min_samples=ms, n_jobs=-1).fit(Xtr)
    core = Xtr[db.core_sample_indices_]
    if len(core) == 0:
        score = knn_te
    else:
        score = NearestNeighbors(n_neighbors=1).fit(core).kneighbors(Xte)[0][:, 0]
    out["DBSCAN"] = (score, time.time() - t)
    return out


def metrics(y, s):
    n_pos = int(y.sum())
    res = {"auroc": roc_auc_score(y, s), "ap": average_precision_score(y, s)}
    order = np.argsort(-s)

    def pred_top(k):
        pred = np.zeros(len(y), dtype=int)
        pred[order[:max(k, 1)]] = 1
        return pred

    p5 = pred_top(int(round(0.05 * len(y))))                 # alarm budget: flag top 5 %
    res["precision_budget5"] = precision_score(y, p5, zero_division=0)
    res["recall_budget5"] = recall_score(y, p5, zero_division=0)
    res["f1_budget5"] = f1_score(y, p5, zero_division=0)
    res["f1_oracle_k"] = f1_score(y, pred_top(n_pos), zero_division=0)   # ORACLE upper bound
    res["prevalence"] = n_pos / len(y)
    return res


# structural diagnostics
def hopkins(X, rng, m=200):
    n, d = X.shape
    m = min(m, n // 2)
    idx = rng.choice(n, m, replace=False)
    nn = NearestNeighbors(n_neighbors=2).fit(X)
    u = nn.kneighbors(X[idx])[0][:, 1]
    lo, hi = np.percentile(X, 1, axis=0), np.percentile(X, 99, axis=0)
    R = rng.uniform(lo, hi, size=(m, d))
    w = nn.kneighbors(R, n_neighbors=1)[0][:, 0]
    return float(w.sum() / (w.sum() + u.sum()))


def diagnostics(X, use_pca, seed=0, max_n=2000):
    """Label-free structure descriptors (no y anywhere)."""
    rng = np.random.default_rng(seed)
    Z = make_prep(use_pca).fit_transform(X)
    if len(Z) > max_n:
        Z = Z[rng.choice(len(Z), max_n, replace=False)]
    best_k, best_sil = 2, -1
    for k in range(2, 9):
        lab = KMeans(k, n_init=5, random_state=seed).fit_predict(Z)
        sil = silhouette_score(Z, lab)
        if sil > best_sil:
            best_k, best_sil = k, sil
    aris = []
    for b in range(5):
        a = rng.choice(len(Z), len(Z) // 2, replace=False)
        c = rng.choice(len(Z), len(Z) // 2, replace=False)
        ka = KMeans(best_k, n_init=3, random_state=b).fit(Z[a]).predict(Z)
        kc = KMeans(best_k, n_init=3, random_state=b + 100).fit(Z[c]).predict(Z)
        aris.append(adjusted_rand_score(ka, kc))
    kd = NearestNeighbors(n_neighbors=11).fit(Z).kneighbors(Z)[0][:, -1]
    pca = PCA(n_components=0.95, svd_solver="full").fit(Z)
    return {"silhouette_best": best_sil, "best_k": best_k,
            "cluster_stability_ari": float(np.mean(aris)),
            "hopkins": hopkins(Z, rng),
            "knn_tail_ratio": float(np.quantile(kd, .95) / (np.median(kd) + 1e-12)),
            "intrinsic_dim_ratio": pca.n_components_ / Z.shape[1]}


# main
def embed2(Z):
    """2-D PCA of the (preprocessed) test set, for geometry plots only."""
    Z = np.asarray(Z)
    if Z.shape[1] == 1:
        return np.hstack([Z, np.zeros_like(Z)])
    return PCA(n_components=2, random_state=0).fit_transform(Z)


def run_tabular(name, X, y, use_pca, seeds, ecg_rate=None, store=None):
    rows = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        Xs, ys = (subsample_anomalies(X, y, ecg_rate, rng) if ecg_rate else (X, y))
        Xtr, Xte, ytr, yte = train_test_split(Xs, ys, test_size=0.5,
                                              stratify=ys, random_state=seed)
        prep = make_prep(use_pca).fit(Xtr)                    # train only
        Ztr, Zte = prep.transform(Xtr), prep.transform(Xte)
        res = score_all(Ztr, Zte, seed)
        if store is not None and seed == 0:
            store[name] = {"emb": embed2(Zte), "y": yte,
                           "scores": {k: v[0] for k, v in res.items()}}
        for det, (s, sec) in res.items():
            rows.append({"dataset": name, "detector": det, "seed": seed,
                         "seconds": sec, **metrics(yte, s)})
    return rows


def run_sensor(d, seeds, store=None):
    rows, n_total = [], None
    for seed in range(seeds):
        Ftr, Fte, yte = sensor_split(d, seed)
        n_total = len(Ftr) + len(Fte)
        if len(Ftr) > 20000:
            Ftr = Ftr[np.random.default_rng(seed).choice(len(Ftr), 20000, replace=False)]
        prep = make_prep(False).fit(Ftr)
        Ztr, Zte = prep.transform(Ftr), prep.transform(Fte)
        res = score_all(Ztr, Zte, seed)
        if store is not None and seed == 0:
            store["Sensor (injected)"] = {"emb": embed2(Zte), "y": yte,
                                          "scores": {k: v[0] for k, v in res.items()}}
        for det, (s, sec) in res.items():
            rows.append({"dataset": "Sensor (injected)", "detector": det, "seed": seed,
                         "seconds": sec, **metrics(yte, s)})
    return rows, n_total


def summarise(raw):
    def ci(x):
        return student_t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
    g = raw.groupby(["dataset", "detector"])
    out = g[["auroc", "ap", "precision_budget5", "recall_budget5", "f1_budget5",
             "f1_oracle_k", "seconds"]].mean().add_suffix("_mean")
    for m in ["auroc", "ap", "f1_budget5", "f1_oracle_k"]:
        out[m + "_ci95"] = g[m].apply(ci)
    out["prevalence"] = g["prevalence"].mean()
    return out.reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--quick", action="store_true", help="skip diagnostics")
    ap.add_argument("--include-extra", action="store_true",
                    help="also run the files in <data>/extra here (normally NOT wanted: run_benchmarks.py does that)")
    ap.add_argument("--steel-normal", default="Bumps,K_Scatch,Other_Faults")
    ap.add_argument("--steel-anom", default="Dirtiness,Stains")
    ap.add_argument("--ecg-rate", type=float, default=None,
                    help="optional: subsample ECG anomalies to this prevalence (e.g. 0.05)")
    # argv given (e.g. from a notebook) -> use it; otherwise read the command line,
    # ignoring unknown args such as the ones Jupyter injects.
    a = ap.parse_args(argv) if argv is not None else ap.parse_known_args()[0]
    d, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    steel_n, steel_a = tuple(a.steel_normal.split(",")), tuple(a.steel_anom.split(","))

    defs = {"Steel Plates": f"Rare fault classes ({', '.join(steel_a)}) vs. background classes ({', '.join(steel_n)})",
            "SECOM": "Failed production runs (label +1)",
            "ECG5000": "Heartbeat classes 2-5 vs. normal class 1"}
    datasets, overview = {}, []
    for name, fn, pca in (("Steel Plates", lambda p: load_steel(p, steel_n, steel_a), False),
                          ("SECOM", load_secom, True),
                          ("ECG5000", load_ecg, False)):
        try:
            X, y = fn(d)
            datasets[name] = (X, y, pca)
            overview.append({"dataset": name, "n": len(X), "d": X.shape[1],
                             "anomalies": int(y.sum()), "rate": float(y.mean()),
                             "definition": defs[name]})
            print(f"{name}: X={X.shape}, anomalies={int(y.sum())} ({y.mean():.2%})")
        except Exception as e:
            print(f"[!] could not load {name}: {e}")
    if a.include_extra and (d / "extra").exists():
        for n, (X, y) in load_extra(d / "extra").items():
            datasets[n] = (X, y, False)
            overview.append({"dataset": n, "n": len(X), "d": X.shape[1],
                             "anomalies": int(y.sum()), "rate": float(y.mean()),
                             "definition": "Benchmark label (y = 1)"})
            print(f"{n}: X={X.shape}, anomalies={int(y.sum())} ({y.mean():.2%})")

    rows, store = [], {}
    for name, (X, y, pca) in datasets.items():
        print(f"running {name} ...")
        rate = a.ecg_rate if name == "ECG5000" else None
        rows += run_tabular(name if rate is None else f"{name} ({rate:.0%} anom.)",
                            X, y, pca, a.seeds, rate, store)
    has_sensor = (d / "sensor-fault-detection.csv").exists()
    if has_sensor:
        print("running Sensor (injected faults) ...")
        r, n_total = run_sensor(d, a.seeds, store)
        rows += r
        yt = store["Sensor (injected)"]["y"]
        overview.append({"dataset": "Sensor (injected)", "n": n_total, "d": 4,
                         "anomalies": int(yt.sum()), "rate": float(yt.mean()),
                         "definition": "Injected spike, stuck-at and drift faults in the held-out last 20 % of the series (counts refer to that test period)"})

    raw = pd.DataFrame(rows)
    raw.to_csv(out / "raw_results.csv", index=False)
    summary = summarise(raw)
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(overview).to_csv(out / "datasets_overview.csv", index=False)
    with open(out / "scores_seed0.pkl", "wb") as f:
        pickle.dump(store, f)
    print(summary.round(3).to_string(index=False))

    if not a.quick:
        diag_inputs = dict(datasets)
        if has_sensor:
            diag_inputs["Sensor (injected)"] = (sensor_split(d, 0)[0], None, False)
        diag = []
        for name, (X, y, pca) in diag_inputs.items():
            print(f"diagnostics {name} ...")
            diag.append({"dataset": name, **diagnostics(X, pca)})
        diag = pd.DataFrame(diag)
        diag.to_csv(out / "diagnostics.csv", index=False)
    print(f"done -> {out.resolve()}")


if __name__ == "__main__":
    main()

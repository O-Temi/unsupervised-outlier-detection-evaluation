#!/usr/bin/env python3
"""
For readers:
Builds every table and figure from the outputs of run_experiments.py.

    python make_outputs.py --results results --out paper_assets
    python make_outputs.py --results results --extra-results results_ecg5 --out paper_assets

--extra-results (optional): a second run made with --ecg-rate 0.05; only its
"... anom." rows are merged in.

Outputs
    paper_assets/figures/fig1..fig7  (.png at 300 DPI + vector .pdf)
    paper_assets/tables/table1..table5 (.tex, booktabs; \\input them in Overleaf)
    paper_assets/udi_components.csv, cost_summary.csv, paper_numbers.md
Figure 8 (decision flowchart) is drawn in LaTeX/TikZ, not here.
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata, spearmanr

DET = ["LOF", "IsolationForest", "DBSCAN", "kNN", "PCA-recon"]
DET_LABEL = {"LOF": "LOF", "IsolationForest": "Isolation Forest", "DBSCAN": "DBSCAN",
             "kNN": "kNN", "PCA-recon": "PCA-recon"}
COL = {"LOF": "#0072B2", "IsolationForest": "#D55E00", "DBSCAN": "#009E73",
       "kNN": "#CC79A7", "PCA-recon": "#E69F00"}
CORE_NAMES = ["Sensor (injected)", "Steel Plates", "SECOM", "ECG5000"]
COMP_COLS = ["Silhouette", "Stability", "Hopkins", "Tail", "LowDim"]

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "savefig.dpi": 300, "figure.dpi": 120})


# helpers
def short(n):
    return n.replace(" (injected)", "").replace(" anom.)", " anomalies)")


def base(n):
    return n.split(" (")[0] if "anom." in n else n


def esc(t):
    t = str(t)
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"),
                 ("$", "\\$"), ("#", "\\#"), ("_", "\\_")):
        t = t.replace(a, b)
    return t


def save_fig(fig, out, name):
    d = out / "figures"
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(d / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  figure:", name)


def write_tex(out, name, text):
    d = out / "tables"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.tex").write_text(text, encoding="utf-8")
    print("  table: ", name)


def get(summ, ds, det, col):
    r = summ[(summ.dataset == ds) & (summ.detector == det)]
    return float(r[col].values[0]) if len(r) else np.nan


# UDI + cost
def components(diag):
    """Label-free UDI v2: equal-weight mean of five 0-1 components (no fitted weights)."""
    c = pd.DataFrame({"dataset": diag["dataset"]})
    c["Silhouette"] = diag.silhouette_best.clip(lower=0, upper=1)
    c["Stability"] = diag.cluster_stability_ari.clip(0, 1)
    c["Hopkins"] = ((diag.hopkins - 0.5) * 2).clip(0, 1)
    c["Tail"] = 1 - 1 / diag.knn_tail_ratio.clip(lower=1)
    c["LowDim"] = 1 - diag.intrinsic_dim_ratio.clip(0, 1)
    c["UDI"] = c[COMP_COLS].mean(axis=1)
    return c


def spearman_stats(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return np.nan, np.nan, (np.nan, np.nan)
    rho, p = spearmanr(x, y)
    loo = [spearmanr(np.delete(x, i), np.delete(y, i))[0] for i in range(len(x))] if len(x) >= 4 else [np.nan]
    return rho, p, (np.nanmin(loo), np.nanmax(loo))


def cost_curve(y, s, r, qs):
    """Expected cost per sample when flagging the top-q fraction. c_FP = 1, c_FN = r."""
    order = np.argsort(-s)
    tp = np.cumsum(y[order])
    n, pos = len(y), int(y.sum())
    out = []
    for q in qs:
        k = max(int(np.ceil(q * n)), 1)
        fp = k - tp[k - 1]
        fn = pos - tp[k - 1]
        out.append((fp + r * fn) / n)
    return np.array(out)


# figures
def fig_performance(summ, core, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    w = 0.8 / len(DET)
    for ax, (m, ttl) in zip(axes, [("auroc", "ROC-AUC"), ("ap", "PR-AUC (average precision)")]):
        for j, det in enumerate(DET):
            v = [get(summ, ds, det, f"{m}_mean") for ds in core]
            e = np.nan_to_num([get(summ, ds, det, f"{m}_ci95") for ds in core])
            x = np.arange(len(core)) + (j - (len(DET) - 1) / 2) * w
            ax.bar(x, v, w, yerr=e, color=COL[det], label=DET_LABEL[det],
                   capsize=1.5, error_kw={"lw": 0.7})
        if m == "ap":
            for i, ds in enumerate(core):
                pv = summ[summ.dataset == ds].prevalence.mean()
                ax.hlines(pv, i - 0.42, i + 0.42, colors="k", linestyles="--", lw=0.9)
        else:
            ax.axhline(0.5, color="k", ls="--", lw=0.9)
        ax.set_xticks(range(len(core)))
        ax.set_xticklabels([short(d) for d in core], rotation=15, ha="right")
        ax.set_title(ttl)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Mean over seeds (95 % CI)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.07), frameon=False)
    fig.text(0.5, -0.04, "Dashed lines: chance level (ROC-AUC 0.5; PR-AUC = anomaly prevalence)",
             ha="center", fontsize=8)
    fig.tight_layout()
    save_fig(fig, out, "fig1_performance")


def fig_geometry(store, core, out):
    ds_list = [d for d in core if d in store][:4]
    if not ds_list:
        return
    nc = 2
    nr = int(np.ceil(len(ds_list) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(7.2, 3.2 * nr), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, ds in zip(axes.ravel(), ds_list):
        emb, y = store[ds]["emb"], store[ds]["y"]
        nrm = np.where(y == 0)[0]
        if len(nrm) > 2500:
            nrm = rng.choice(nrm, 2500, replace=False)
        an = np.where(y == 1)[0]
        ax.scatter(emb[nrm, 0], emb[nrm, 1], s=3, c="#B0B0B0", alpha=0.5, label="Normal", linewidths=0)
        ax.scatter(emb[an, 0], emb[an, 1], s=7, c="#D55E00", alpha=0.8, label="Anomaly", linewidths=0)
        ax.set_title(f"{short(ds)} (anomalies: {y.mean():.1%})")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    for ax in axes.ravel()[len(ds_list):]:
        ax.axis("off")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.02), frameon=False, markerscale=2)
    fig.tight_layout()
    save_fig(fig, out, "fig2_geometry")


def fig_score_dist(store, summ, core, out):
    ds_list = [d for d in core if d in store][:4]
    if not ds_list:
        return
    nc = 2
    nr = int(np.ceil(len(ds_list) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(7.2, 2.6 * nr), squeeze=False)
    for ax, ds in zip(axes.ravel(), ds_list):
        best = max(DET, key=lambda k: np.nan_to_num(get(summ, ds, k, "auroc_mean"), nan=-1))
        s = store[ds]["scores"][best]
        y = store[ds]["y"]
        pct = rankdata(s) / len(s)
        bins = np.linspace(0, 1, 21)
        ax.hist(pct[y == 0], bins=bins, density=True, histtype="stepfilled", alpha=0.45, color="#808080", label="Normal")
        ax.hist(pct[y == 1], bins=bins, density=True, histtype="stepfilled", alpha=0.6, color="#D55E00", label="Anomaly")
        ax.set_title(f"{short(ds)}: {DET_LABEL[best]}")
        ax.set_xlabel("Anomaly-score percentile (1 = most anomalous)")
        ax.set_ylabel("Density")
    for ax in axes.ravel()[len(ds_list):]:
        ax.axis("off")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.03), frameon=False)
    fig.tight_layout()
    save_fig(fig, out, "fig3_score_distributions")


def fig_diag_heatmap(comp, order, out):
    c = comp.set_index("dataset").loc[[d for d in order if d in set(comp.dataset)]]
    cols = COMP_COLS + ["UDI"]
    M = c[cols].values
    fig, ax = plt.subplots(figsize=(5.6, 0.34 * len(c) + 1.1))
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(["Silhouette", "Cluster\nstability", "Hopkins", "kNN-tail\nratio", "Low\ndimensionality", "UDI"])
    ax.set_yticks(range(len(c)))
    ax.set_yticklabels([short(i) for i in c.index])
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if M[i, j] < 0.55 else "black")
    ax.axvline(len(COMP_COLS) - 0.5, color="white", lw=2)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    fig.tight_layout()
    save_fig(fig, out, "fig4_diagnostics_heatmap")


def best_auroc_table(summ):
    s = summ[~summ.dataset.str.contains("anom.")]
    idx = s.groupby("dataset")["auroc_mean"].idxmax()
    return s.loc[idx, ["dataset", "detector", "auroc_mean"]].rename(
        columns={"detector": "best_detector", "auroc_mean": "best_auroc"})


def fig_udi(comp, summ, core, out):
    m = comp.merge(best_auroc_table(summ), on="dataset")
    if len(m) < 3:
        print("  (fig5 skipped: <3 datasets with diagnostics)")
        return m, (np.nan, np.nan, (np.nan, np.nan))
    rho, p, loo = spearman_stats(m.UDI, m.best_auroc)
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    is_core = m.dataset.isin(CORE_NAMES)
    ax.scatter(m.UDI[~is_core], m.best_auroc[~is_core], c="#808080", s=26, label="Benchmark datasets")
    ax.scatter(m.UDI[is_core], m.best_auroc[is_core], c="#D55E00", s=36, label="Thesis datasets")
    for _, r in m.iterrows():
        ax.annotate(short(r.dataset), (r.UDI, r.best_auroc), fontsize=6.5,
                    xytext=(3, 3), textcoords="offset points")
    if len(m) >= 3 and m.UDI.std() > 0:
        k, b = np.polyfit(m.UDI, m.best_auroc, 1)
        xs = np.linspace(m.UDI.min(), m.UDI.max(), 20)
        ax.plot(xs, k * xs + b, "k--", lw=0.8)
    ax.set_xlabel("UDI (label-free)")
    ax.set_ylabel("Best ROC-AUC over detectors")
    ax.set_title(f"Spearman $\\rho$ = {rho:.2f} (p = {p:.3f}, n = {len(m)})")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    save_fig(fig, out, "fig5_udi_validation")
    return m, (rho, p, loo)


def fig_cost(cost_rows, store, core, out, r=10):
    ds_list = [d for d in core if d in store][:4]
    if not ds_list:
        return
    qs = np.linspace(0.005, 0.30, 60)
    nc = 2
    nr = int(np.ceil(len(ds_list) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(7.2, 2.7 * nr), squeeze=False)
    for ax, ds in zip(axes.ravel(), ds_list):
        y = store[ds]["y"]
        for det in DET:
            if det in store[ds]["scores"]:
                ax.plot(qs * 100, cost_curve(y, store[ds]["scores"][det], r, qs),
                        color=COL[det], lw=1.3, label=DET_LABEL[det])
        ax.axhline(r * y.mean(), color="k", ls="--", lw=0.9, label="Flag nothing")
        ax.set_title(short(ds))
        ax.set_xlabel("Share of samples flagged (%)")
        ax.set_ylabel(f"Cost per sample ($c_{{FN}}/c_{{FP}}$ = {r})")
    for ax in axes.ravel()[len(ds_list):]:
        ax.axis("off")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.03), frameon=False)
    fig.tight_layout()
    save_fig(fig, out, "fig6_cost_profiles")


def fig_rank(summ, out):
    s = summ[~summ.dataset.str.contains("anom.")]
    piv = s.pivot(index="dataset", columns="detector", values="auroc_mean")[DET]
    ranks = piv.apply(lambda r: pd.Series(rankdata(-r.values), index=r.index), axis=1)
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    mean, std = ranks.mean(), ranks.std().fillna(0)
    ypos = np.arange(len(DET))
    ax.barh(ypos, mean[DET], xerr=std[DET], color=[COL[d] for d in DET], alpha=0.85,
            error_kw={"lw": 0.8}, capsize=2)
    for i, d in enumerate(DET):
        ax.scatter(ranks[d], np.full(len(ranks), i), s=9, c="k", alpha=0.5, zorder=3)
    ax.set_yticks(ypos)
    ax.set_yticklabels([DET_LABEL[d] for d in DET])
    ax.invert_yaxis()
    ax.set_xlabel(f"Mean rank by ROC-AUC (1 = best), {len(ranks)} datasets")
    ax.set_xlim(0.8, len(DET) + 0.2)
    fig.tight_layout()
    save_fig(fig, out, "fig7_rank_robustness")
    return ranks


# tables
def table_overview(ov, order):
    ov = ov.set_index("dataset").loc[[d for d in order if d in set(ov.dataset)]].reset_index()
    L = ["\\begin{table}[H]", "\\caption{Datasets used in this study. Anomaly counts for the Sensor series refer to the held-out test period.\\label{tab:datasets}}",
         "\\centering", "\\small", "\\begin{tabular}{lrrrrp{6.3cm}}", "\\toprule",
         "Dataset & $N$ & $d$ & Anomalies & Rate (\\%) & Anomaly definition \\\\", "\\midrule"]
    for _, r in ov.iterrows():
        n_s = f"{int(r.n):,}".replace(",", "{,}")
        a_s = f"{int(r.anomalies):,}".replace(",", "{,}")
        L.append(f"{esc(short(r.dataset))} & {n_s} & {int(r.d)} & {a_s} & {100 * r.rate:.2f} & {esc(r.definition)} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(L)


def table_performance(summ, core):
    ncol = 1 + 2 * len(core)
    L = ["\\begin{table}[H]", "\\caption{ROC-AUC and PR-AUC (mean $\\pm$ 95\\% CI over random train/test splits). Best mean per column in bold; the last row gives the chance level.\\label{tab:performance}}",
         "\\centering", "\\scriptsize", "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{l" + "cc" * len(core) + "}", "\\toprule",
         "Detector & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{esc(short(d))}}}" for d in core) + " \\\\"]
    L.append(" ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(core))))
    L.append("& " + " & ".join("ROC-AUC & PR-AUC" for _ in core) + " \\\\")
    L.append("\\midrule")
    best = {}
    for ds in core:
        for m in ("auroc", "ap"):
            vals = {d: get(summ, ds, d, f"{m}_mean") for d in DET}
            best[(ds, m)] = max(vals, key=lambda k: np.nan_to_num(vals[k], nan=-1))
    for det in DET:
        cells = []
        for ds in core:
            for m in ("auroc", "ap"):
                mu, ci = get(summ, ds, det, f"{m}_mean"), get(summ, ds, det, f"{m}_ci95")
                txt = f"{mu:.3f} $\\pm$ {np.nan_to_num(ci):.3f}"
                cells.append(f"\\textbf{{{txt}}}" if best[(ds, m)] == det else txt)
        L.append(f"{DET_LABEL[det]} & " + " & ".join(cells) + " \\\\")
    L.append("\\midrule")
    chance = []
    for ds in core:
        chance += ["0.500", f"{summ[summ.dataset == ds].prevalence.mean():.3f}"]
    L.append("Chance level & " + " & ".join(chance) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    return "\n".join(L)


def table_threshold(summ, core):
    L = ["\\begin{table}[H]", "\\caption{Threshold-dependent metrics. The alarm budget flags the top 5\\% of scores (no labels needed). $^{\\dagger}$Oracle $F_1$ sets the number of flagged samples to the true number of anomalies; it is an upper bound that cannot be reached without labels.\\label{tab:threshold}}",
         "\\centering", "\\small", "\\begin{tabular}{llcccc}", "\\toprule",
         "Dataset & Detector & Precision@5\\% & Recall@5\\% & $F_1$@5\\% & Oracle $F_1^{\\dagger}$ \\\\", "\\midrule"]
    for k, ds in enumerate(core):
        for j, det in enumerate(DET):
            g = lambda c: get(summ, ds, det, c)
            L.append(f"{esc(short(ds)) if j == 0 else ''} & {DET_LABEL[det]} & {g('precision_budget5_mean'):.3f} & "
                     f"{g('recall_budget5_mean'):.3f} & {g('f1_budget5_mean'):.3f} & {g('f1_oracle_k_mean'):.3f} \\\\")
        if k < len(core) - 1:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(L)


def table_udi(comp, summ, order, stats):
    rho, p, (lo, hi) = stats
    m = comp.merge(best_auroc_table(summ), on="dataset")
    m["o"] = m.dataset.map({d: i for i, d in enumerate(order)}).fillna(99)
    m = m.sort_values(["o", "dataset"])
    L = ["\\begin{table}[H]", "\\caption{Label-free diagnostic components (0--1, higher = more structure favouring detection), the resulting UDI (equal-weight mean), and the best ROC-AUC achieved by any detector. Exploratory: the UDI is not claimed as a validated predictor.\\label{tab:udi}}",
         "\\centering", "\\small", "\\begin{tabular}{lccccccc}", "\\toprule",
         "Dataset & Silh. & Stab. & Hopk. & Tail & LowDim & UDI & Best ROC-AUC (detector) \\\\", "\\midrule"]
    for _, r in m.iterrows():
        L.append(f"{esc(short(r.dataset))} & {r.Silhouette:.2f} & {r.Stability:.2f} & {r.Hopkins:.2f} & {r.Tail:.2f} & "
                 f"{r.LowDim:.2f} & {r.UDI:.2f} & {r.best_auroc:.3f} ({DET_LABEL[r.best_detector]}) \\\\")
    L.append("\\midrule")
    L.append(f"\\multicolumn{{8}}{{l}}{{Spearman $\\rho$(UDI, best ROC-AUC) = {rho:.2f} ($p$ = {p:.3f}, $n$ = {len(m)}); leave-one-out range [{lo:.2f}, {hi:.2f}]}} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(L)


def table_cost(cost_df, r=10):
    c = cost_df[cost_df.r == r]
    L = ["\\begin{table}[H]", f"\\caption{{Expected misclassification cost per sample when a missed anomaly costs {r} times a false alarm. The best operating point is chosen over the share of samples flagged (0.5--30\\%).\\label{{tab:cost}}}}",
         "\\centering", "\\small", "\\begin{tabular}{lccccc}", "\\toprule",
         "Dataset & Flag nothing & Best detector & Min. cost & Share flagged (\\%) & Saving (\\%) \\\\", "\\midrule"]
    for _, x in c.iterrows():
        L.append(f"{esc(short(x.dataset))} & {x.baseline:.3f} & {esc(x.best_detector)} & {x.min_cost:.3f} & {x.best_q * 100:.1f} & {x.saving * 100:.1f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(L)


def cost_summary(store, core, rs=(1, 5, 10, 50)):
    qs = np.linspace(0.005, 0.30, 60)
    rows = []
    for ds in core:
        if ds not in store:
            continue
        y = store[ds]["y"]
        for r in rs:
            base_cost = r * y.mean()
            best = (np.inf, None, None)
            for det, s in store[ds]["scores"].items():
                cc = cost_curve(y, s, r, qs)
                i = int(np.argmin(cc))
                if cc[i] < best[0]:
                    best = (cc[i], DET_LABEL.get(det, det), qs[i])
            if best[0] >= base_cost:
                rows.append({"dataset": ds, "r": r, "baseline": base_cost, "best_detector": "none pays off",
                             "min_cost": base_cost, "best_q": 0.0, "saving": 0.0})
            else:
                rows.append({"dataset": ds, "r": r, "baseline": base_cost, "best_detector": best[1],
                             "min_cost": best[0], "best_q": best[2], "saving": (base_cost - best[0]) / base_cost})
    return pd.DataFrame(rows)


# main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--extra-results", default=None)
    ap.add_argument("--out", default="paper_assets")
    a = ap.parse_args(argv) if argv is not None else ap.parse_known_args()[0]
    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    summ = pd.read_csv(res / "summary.csv")
    if "precision_budget5_mean" not in summ.columns:
        raise SystemExit("summary.csv is from the old script. Re-run the UPDATED run_experiments.py first.")
    store = pickle.load(open(res / "scores_seed0.pkl", "rb")) if (res / "scores_seed0.pkl").exists() else {}
    diag = pd.read_csv(res / "diagnostics.csv") if (res / "diagnostics.csv").exists() else None
    ov = pd.read_csv(res / "datasets_overview.csv") if (res / "datasets_overview.csv").exists() else None
    if a.extra_results:
        ex = Path(a.extra_results)
        s2 = pd.read_csv(ex / "summary.csv")
        summ = pd.concat([summ, s2[s2.dataset.str.contains("anom.")]], ignore_index=True)
        if (ex / "scores_seed0.pkl").exists():
            st2 = pickle.load(open(ex / "scores_seed0.pkl", "rb"))
            store.update({k: v for k, v in st2.items() if "anom." in k})

    names = list(dict.fromkeys(summ.dataset))
    core = [n for n in CORE_NAMES if n in names] + [n for n in names if "anom." in n]
    others = [n for n in names if n not in core]
    order = core + sorted(others)
    print(f"core datasets: {core}\nother datasets: {others}")

    print("Figures")
    fig_performance(summ, core, out)
    fig_geometry(store, core, out)
    fig_score_dist(store, summ, core, out)
    comp, stats, m = None, (np.nan, np.nan, (np.nan, np.nan)), None
    if diag is not None:
        comp = components(diag)
        comp.to_csv(out / "udi_components.csv", index=False)
        fig_diag_heatmap(comp, [d for d in order if d in set(comp.dataset)], out)
        m, stats = fig_udi(comp, summ, core, out)
    else:
        print("  (no diagnostics.csv: run run_experiments.py WITHOUT --quick for fig4/fig5/table4)")
    cdf = cost_summary(store, core)
    if len(cdf):
        cdf.to_csv(out / "cost_summary.csv", index=False)
        fig_cost(cdf, store, core, out)
    fig_rank(summ, out)

    print("Tables")
    if ov is not None:
        write_tex(out, "table1_datasets", table_overview(ov, order))
    write_tex(out, "table2_performance", table_performance(summ, core))
    write_tex(out, "table3_threshold", table_threshold(summ, core))
    if comp is not None:
        write_tex(out, "table4_udi", table_udi(comp, summ, order, stats))
    if len(cdf):
        write_tex(out, "table5_cost", table_cost(cdf))

    # numbers I intend to use
    L = ["# Numbers for the paper text (auto-generated)\n"]
    for ds in core:
        v = {d: get(summ, ds, d, "auroc_mean") for d in DET}
        b = max(v, key=lambda k: np.nan_to_num(v[k], nan=-1))
        L.append(f"- **{short(ds)}**: best ROC-AUC {v[b]:.3f} ({DET_LABEL[b]}); range over detectors "
                 f"{np.nanmin(list(v.values())):.3f}-{np.nanmax(list(v.values())):.3f}; "
                 f"prevalence {summ[summ.dataset == ds].prevalence.mean():.3f}")
    if comp is not None and not np.isnan(stats[0]):
        L.append(f"\n- UDI vs best ROC-AUC: Spearman rho = {stats[0]:.2f} (p = {stats[1]:.3f}, n = {len(m)}), "
                 f"leave-one-out range [{stats[2][0]:.2f}, {stats[2][1]:.2f}]")
    if len(cdf):
        for _, x in cdf[cdf.r == 10].iterrows():
            L.append(f"- Cost (r=10) {short(x.dataset)}: saving {x.saving * 100:.1f}% with {x.best_detector}")
    L.append("\nFigure map: Fig1 performance | Fig2 geometry | Fig3 score distributions | Fig4 diagnostics heatmap | "
             "Fig5 UDI validation | Fig6 cost profiles | Fig7 rank robustness | Fig8 flowchart (TikZ, to be written)")
    (out / "paper_numbers.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\ndone -> {out.resolve()}")


if __name__ == "__main__":
    main()

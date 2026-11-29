#!/usr/bin/env python3
"""
Benchmark extension. Runs the same protocol on extra public datasets (data/extra/*.mat|*.npz), then merges them with the core results (results/summary.csv, results/diagnostics.csv) to test:
(1) whether label-free diagnostics / UDI relate to detector performance, and
(2) how the five detectors rank across all datasets (Friedman test + Nemenyi critical difference).

Nothing here touches the core results. Outputs go to results_bench/ and paper_assets_bench/.

If you want to run it, put this file in the same folder as run_experiments.py and make_outputs.py, then:
    python run_benchmarks.py --seeds 10
(notebook:  main(["--seeds", "10"])   after removing the last two lines of this file)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, rankdata
from sklearn.model_selection import train_test_split

try:
    from run_experiments import load_extra, run_tabular, diagnostics, summarise, subsample_anomalies
    from make_outputs import (components, spearman_stats, best_auroc_table, esc, short,
                              DET, DET_LABEL, COL, COMP_COLS, save_fig, write_tex)
except ImportError as e:
    raise SystemExit(f"Save run_benchmarks.py in the SAME folder as run_experiments.py and "
                     f"make_outputs.py (import failed: {e})")

NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850}   # Demsar (2006), alpha = 0.05


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m, adj, run = len(p), np.empty(len(p)), 0.0
    for i, idx in enumerate(order):
        run = max(run, (m - i) * p[idx])
        adj[idx] = min(run, 1.0)
    return adj


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/extra")
    ap.add_argument("--core-results", default="results")
    ap.add_argument("--out", default="results_bench")
    ap.add_argument("--assets", default="paper_assets_bench")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--max-n", type=int, default=8000, help="stratified subsample for very large files")
    ap.add_argument("--anom-rate", type=float, default=None,
                    help="sensitivity analysis: cap benchmark anomaly prevalence at this rate (e.g. 0.05); "
                         "use together with --out results_bench5 --assets paper_assets_bench5")
    a = ap.parse_args(argv) if argv is not None else ap.parse_known_args()[0]
    out, assets, core = Path(a.out), Path(a.assets), Path(a.core_results)
    out.mkdir(parents=True, exist_ok=True)
    assets.mkdir(parents=True, exist_ok=True)

    if not (core / "summary.csv").exists():
        raise SystemExit(f"Core results not found: {core / 'summary.csv'}. Run from the project folder "
                         f"(the one containing 'results'), or pass --core-results <folder>.")
    # load + run benchmarks
    found = load_extra(Path(a.data))
    if not found:
        raise SystemExit(f"No .mat/.npz files with arrays X and y in {a.data}")
    rows, diag, ov, notes = [], [], [], []
    for name, (X, y) in found.items():
        y = (np.asarray(y).ravel() == 1).astype(int)
        if len(X) > a.max_n:
            X, _, y, _ = train_test_split(X, y, train_size=a.max_n, stratify=y, random_state=0)
        if y.sum() < 10 or (len(y) - y.sum()) < 10:
            msg = f"SKIPPED {name}: needs >= 10 anomalies and >= 10 normal points (has {int(y.sum())}/{len(y)})"
            print(msg); notes.append(msg); continue
        rate = a.anom_rate if (a.anom_rate and y.mean() > a.anom_rate) else None
        Xd, yd = (subsample_anomalies(X, y, rate, np.random.default_rng(0)) if rate else (X, y))
        if yd.sum() < 10:
            msg = f"SKIPPED {name}: only {int(yd.sum())} anomalies after capping prevalence at {rate:.0%}"
            print(msg); notes.append(msg); continue
        print(f"running {name}: X={Xd.shape}, anomalies={int(yd.sum())} ({yd.mean():.2%})"
              + (f"  [capped from {y.mean():.1%}]" if rate else ""))
        rows += run_tabular(name, X, y, False, a.seeds, ecg_rate=rate)     # per-seed anomaly subsampling
        diag.append({"dataset": name, **diagnostics(Xd, False)})
        ov.append({"dataset": name, "n": len(Xd), "d": Xd.shape[1], "anomalies": int(yd.sum()),
                   "rate": float(yd.mean()), "definition": "Benchmark label (y = 1)"
                   + (f", anomalies capped at {a.anom_rate:.0%}" if rate else "")})
    raw = pd.DataFrame(rows)
    raw.to_csv(out / "raw_bench.csv", index=False)
    bsum = summarise(raw)
    bsum.to_csv(out / "summary_bench.csv", index=False)
    pd.DataFrame(diag).to_csv(out / "diagnostics_bench.csv", index=False)
    pd.DataFrame(ov).to_csv(out / "overview_bench.csv", index=False)
    for (ds, det), g in raw.groupby(["dataset", "detector"]):          # degenerate-score guard
        if g.auroc.std() == 0 and abs(g.auroc.mean() - 0.5) < 1e-9:
            msg = f"WARNING constant scores: {ds} / {det} (check preprocessing)"
            print(msg); notes.append(msg)

    # merge with core
    bench_names = set(bsum.dataset)

    def not_bench(df):      # if the core folder already contains benchmark files, keep the benchmark rows only
        return df[~df.dataset.isin(bench_names)]

    csum = not_bench(pd.read_csv(core / "summary.csv"))
    csum = csum[~csum.dataset.str.contains("anom.")]
    summ = pd.concat([csum, bsum], ignore_index=True)
    cdiag = pd.read_csv(core / "diagnostics.csv") if (core / "diagnostics.csv").exists() else pd.DataFrame()
    diag_all = pd.concat([not_bench(cdiag) if len(cdiag) else cdiag, pd.DataFrame(diag)], ignore_index=True)
    ov_all = pd.concat([not_bench(pd.read_csv(core / "datasets_overview.csv")), pd.DataFrame(ov)], ignore_index=True)
    core_names = list(dict.fromkeys(csum.dataset))
    order = core_names + sorted(n for n in dict.fromkeys(summ.dataset) if n not in core_names)
    pivot = summ.pivot(index="dataset", columns="detector", values="auroc_mean")[DET].loc[order]
    N = len(pivot)
    print(f"\n{N} datasets in the combined analysis")

    # ranks, Friedman, Nemenyi
    ranks = pivot.apply(lambda r: pd.Series(rankdata(-r.values), index=r.index), axis=1)
    mean_rank = ranks.mean()
    wins = ranks.apply(lambda c: (c == 1).sum())
    fr_stat, fr_p = friedmanchisquare(*[pivot[d].values for d in DET]) if N >= 3 else (np.nan, np.nan)
    cd = NEMENYI_Q05[len(DET)] * np.sqrt(len(DET) * (len(DET) + 1) / (6 * N))
    sig_pairs = [(DET_LABEL[x], DET_LABEL[y]) for i, x in enumerate(DET) for y in DET[i + 1:]
                 if abs(mean_rank[x] - mean_rank[y]) > cd]

    # diagnostics vs performance
    comp = components(diag_all)
    m = comp.merge(best_auroc_table(summ), on="dataset")
    m["mean_auroc"] = m.dataset.map(pivot.mean(axis=1))
    stat_rows = []
    for col in COMP_COLS + ["UDI"]:
        rho_b, p_b, (lo, hi) = spearman_stats(m[col], m.best_auroc)
        rho_m, p_m, _ = spearman_stats(m[col], m.mean_auroc)
        stat_rows.append({"measure": col, "rho_best": rho_b, "p_best": p_b, "loo_lo": lo, "loo_hi": hi,
                          "rho_mean": rho_m, "p_mean": p_m})
    st = pd.DataFrame(stat_rows)
    st["p_best_holm"] = holm(st.p_best.fillna(1.0).values)
    st.to_csv(out / "diagnostic_vs_performance_stats.csv", index=False)
    m.to_csv(out / "udi_vs_auroc_all_datasets.csv", index=False)
    heat = pd.DataFrame({det: [spearman_stats(m.set_index("dataset").loc[pivot.index.intersection(m.dataset), c],
                                              pivot.loc[pivot.index.intersection(m.dataset), det])[0]
                               for c in COMP_COLS] for det in DET}, index=COMP_COLS)
    heat.to_csv(out / "diagnostic_detector_spearman.csv")

    # figures
    print("Figures")
    # B1: UDI vs best AUROC
    fig, ax = plt.subplots(figsize=(3.8, 3.3))
    isc = m.dataset.isin(core_names)
    ax.scatter(m.UDI[~isc], m.best_auroc[~isc], c="#808080", s=26, label="Benchmark datasets")
    ax.scatter(m.UDI[isc], m.best_auroc[isc], c="#D55E00", s=36, label="Thesis datasets")
    xr, yr = max(np.ptp(m.UDI), 1e-9), max(np.ptp(m.best_auroc), 1e-9)
    placed = []
    for _, r in m.sort_values("best_auroc").iterrows():      # nudge a label up if a neighbour is close
        dy = 3
        for px, py in placed:
            if abs(r.UDI - px) < 0.08 * xr and abs(r.best_auroc - py) < 0.06 * yr:
                dy += 8
        placed.append((r.UDI, r.best_auroc))
        ax.annotate(short(r.dataset), (r.UDI, r.best_auroc), fontsize=6, xytext=(3, dy), textcoords="offset points")
    if len(m) >= 3 and m.UDI.std() > 0:
        k, b = np.polyfit(m.UDI, m.best_auroc, 1)
        xs = np.linspace(m.UDI.min(), m.UDI.max(), 20)
        ax.plot(xs, k * xs + b, "k--", lw=0.8)
    u = st[st.measure == "UDI"].iloc[0]
    ax.set_xlabel("UDI (label-free)")
    ax.set_ylabel("Best ROC-AUC over detectors")
    ax.set_title(f"Spearman $\\rho$ = {u.rho_best:.2f} (p = {u.p_best:.3f}, M = {len(m)})", pad=12)
    ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] + 0.08)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    save_fig(fig, assets, "figB1_udi_validation_all")

    # B2: mean ranks with Nemenyi CD
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    ypos = np.arange(len(DET))
    ax.barh(ypos, mean_rank[DET], color=[COL[d] for d in DET], alpha=0.85)
    for i, d in enumerate(DET):
        ax.scatter(ranks[d], np.full(N, i), s=8, c="k", alpha=0.4, zorder=3)
    ax.set_yticks(ypos)
    ax.set_yticklabels([DET_LABEL[d] for d in DET])
    ax.invert_yaxis()
    ax.set_xlim(0.8, len(DET) + 0.2)
    ax.set_xlabel(f"Mean rank by ROC-AUC (1 = best), M = {N} datasets")
    ax.set_ylim(len(DET) + 0.1, -0.6)
    ax.plot([1, 1 + cd], [len(DET) - 0.3] * 2, "k-", lw=2)
    ax.text(1 + cd / 2, len(DET) - 0.45, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_title(f"Friedman p = {fr_p:.3g}" if N >= 3 else "")
    fig.tight_layout()
    save_fig(fig, assets, "figB2_rank_critical_difference")

    # B3: diagnostics x detector correlations
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    im = ax.imshow(heat.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(DET)))
    ax.set_xticklabels([DET_LABEL[d] for d in DET], rotation=25, ha="right")
    ax.set_yticks(range(len(COMP_COLS)))
    ax.set_yticklabels(["Silhouette", "Stability", "Hopkins", "kNN-tail", "Low dim."])
    ax.grid(False)
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            v = heat.values[i, j]
            ax.text(j, i, "n/a" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=7.5)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Spearman $\\rho$")
    ax.set_title(f"Diagnostic vs detector ROC-AUC (M = {N})")
    fig.tight_layout()
    save_fig(fig, assets, "figB3_diagnostic_detector_correlation")

    # B4: per-dataset ROC-AUC dot plot
    srt = pivot.assign(_b=pivot.max(axis=1)).sort_values("_b").drop(columns="_b")
    fig, ax = plt.subplots(figsize=(5.2, 0.3 * N + 1.0))
    for det in DET:
        ax.scatter(srt[det], np.arange(N), s=22, color=COL[det], label=DET_LABEL[det], zorder=3)
    ax.axvline(0.5, color="k", ls="--", lw=0.8)
    ax.set_yticks(range(N))
    ax.set_yticklabels([short(i) for i in srt.index])
    ax.set_xlabel("ROC-AUC (mean over seeds)")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=7)
    fig.tight_layout()
    save_fig(fig, assets, "figB4_auroc_by_dataset")

    # tables
    print("Tables")
    ovx = ov_all.set_index("dataset")
    L = ["\\begin{table}[H]", "\\caption{ROC-AUC (mean $\\pm$ 95\\% CI over random splits) on the four thesis datasets (top) and the public benchmark datasets (bottom"
         + (f", anomalies capped at {a.anom_rate:.0%}" if a.anom_rate else "")
         + "). Best per row in bold. Mean rank (1 = best) and number of wins are given in the last rows. For the Sensor series, $N$ is the full series length and the anomaly rate refers to the held-out test period.\\label{tab:allbench}}",
         "\\centering", "\\scriptsize", "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{lrrr" + "c" * len(DET) + "}", "\\toprule",
         "Dataset & $N$ & $d$ & Anom.\\,(\\%) & " + " & ".join(DET_LABEL[d] for d in DET) + " \\\\", "\\midrule"]
    for i, ds in enumerate(order):
        if i == len(core_names):
            L.append("\\midrule")
        vals = {d: pivot.loc[ds, d] for d in DET}
        best = max(vals, key=lambda k: np.nan_to_num(vals[k], nan=-1))
        cells = []
        for d in DET:
            ci = summ[(summ.dataset == ds) & (summ.detector == d)].auroc_ci95.values[0]
            t = f"{vals[d]:.3f} $\\pm$ {np.nan_to_num(ci):.3f}"
            cells.append(f"\\textbf{{{t}}}" if d == best else t)
        o = ovx.loc[ds]
        n_s = f"{int(o.n):,}".replace(",", "{,}")
        L.append(f"{esc(short(ds))} & {n_s} & {int(o.d)} & {100 * o.rate:.1f} & " + " & ".join(cells) + " \\\\")
    L.append("\\midrule")
    L.append("Mean rank & & & & " + " & ".join(f"{mean_rank[d]:.2f}" for d in DET) + " \\\\")
    L.append("Wins & & & & " + " & ".join(str(int(wins[d])) for d in DET) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    write_tex(assets, "tableB1_all_datasets", "\n".join(L))

    names = {"Silhouette": "Silhouette", "Stability": "Cluster stability", "Hopkins": "Hopkins",
             "Tail": "kNN-tail ratio", "LowDim": "Low dimensionality", "UDI": "UDI (equal-weight mean)"}
    L = ["\\begin{table}[H]", f"\\caption{{Spearman correlation between label-free diagnostics and detector performance across {N} datasets (exploratory). $p$-values are uncorrected; Holm-adjusted values refer to the best-ROC-AUC test. LOO = leave-one-dataset-out range.\\label{{tab:udi_stats}}}}",
         "\\centering", "\\small", "\\begin{tabular}{lccccc}", "\\toprule",
         "Measure & $\\rho$ (best AUC) & $p$ & $p_{\\mathrm{Holm}}$ & LOO range & $\\rho$ (mean AUC) \\\\", "\\midrule"]
    for _, r in st.iterrows():
        L.append(f"{names[r.measure]} & {r.rho_best:.2f} & {r.p_best:.3f} & {r.p_best_holm:.3f} & "
                 f"[{r.loo_lo:.2f}, {r.loo_hi:.2f}] & {r.rho_mean:.2f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write_tex(assets, "tableB2_diagnostic_statistics", "\n".join(L))

    mm = m.copy()
    mm["o"] = mm.dataset.map({d: i for i, d in enumerate(order)})
    mm = mm.sort_values("o")
    L = ["\\begin{table}[H]", "\\caption{Label-free diagnostic components (0--1, higher = more structure favouring detection), the equal-weight UDI, and the best ROC-AUC achieved by any detector, for the thesis datasets (top) and the benchmark datasets (bottom).\\label{tab:diag_all}}",
         "\\centering", "\\small", "\\begin{tabular}{lccccccc}", "\\toprule",
         "Dataset & Silh. & Stab. & Hopk. & Tail & LowDim & UDI & Best ROC-AUC (detector) \\\\", "\\midrule"]
    for i, (_, r) in enumerate(mm.iterrows()):
        if i == len(core_names):
            L.append("\\midrule")
        L.append(f"{esc(short(r.dataset))} & {r.Silhouette:.2f} & {r.Stability:.2f} & {r.Hopkins:.2f} & {r.Tail:.2f} & "
                 f"{r.LowDim:.2f} & {r.UDI:.2f} & {r.best_auroc:.3f} ({DET_LABEL[r.best_detector]}) \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write_tex(assets, "tableB3_diagnostics_all", "\n".join(L))

    # some interesting numbers to form oinions
    T = ["# Benchmark numbers (auto-generated)\n", f"- Datasets in combined analysis: {N} ({len(core_names)} thesis + {N - len(core_names)} benchmark)"]
    T.append(f"- Friedman test on ROC-AUC across datasets: chi2 = {fr_stat:.2f}, p = {fr_p:.4g}")
    T.append("- Mean ranks (1 = best): " + ", ".join(f"{DET_LABEL[d]} {mean_rank[d]:.2f}" for d in DET))
    T.append("- Wins: " + ", ".join(f"{DET_LABEL[d]} {int(wins[d])}" for d in DET))
    T.append(f"- Nemenyi critical difference (alpha 0.05): {cd:.2f}; pairs differing by more than CD: "
             + (", ".join(f"{x} vs {y}" for x, y in sig_pairs) if sig_pairs else "none"))
    for _, r in st.iterrows():
        T.append(f"- {names[r.measure]}: rho vs best AUC = {r.rho_best:.2f} (p = {r.p_best:.3f}, Holm {r.p_best_holm:.3f}), "
                 f"LOO [{r.loo_lo:.2f}, {r.loo_hi:.2f}]; vs mean AUC = {r.rho_mean:.2f}")
    T.append("\nPer-dataset best detector: " + "; ".join(
        f"{short(ds)}: {DET_LABEL[pivot.loc[ds].idxmax()]} ({pivot.loc[ds].max():.3f})" for ds in order))
    if notes:
        T.append("\nNotes/warnings:\n" + "\n".join("- " + n for n in notes))
    (assets / "bench_numbers.md").write_text("\n".join(T), encoding="utf-8")
    print("\n".join(T))
    print(f"\ndone -> {assets.resolve()}")


if __name__ == "__main__":
    main()

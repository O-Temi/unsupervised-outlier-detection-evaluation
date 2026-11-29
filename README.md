# Reliability of unsupervised outlier detection: evaluation code

Code accompanying the paper *"How Reliable Is Unsupervised Outlier Detection? A Comparative Evaluation on Sensor-Derived and Public Benchmark Datasets"* (title provisional until 30 November, 2026).

It compares five unsupervised detectors (LOF, Isolation Forest, DBSCAN, kNN distance, PCA reconstruction error) under one protocol: train/test splits, preprocessing fitted on training data only, no label-based tuning, ten fixed random seeds, ROC-AUC / PR-AUC and alarm-budget F1, plus label-free structure diagnostics (the UDI) and a cost analysis.

## Files
| File | Purpose |
|---|---|
| `run_experiments.py` | Four primary datasets (Sensor with injected faults, Steel Plates, SECOM, ECG5000) |
| `run_benchmarks.py` | Seven ADBench datasets, merged with the primary results; Friedman/Nemenyi tests; UDI statistics |
| `make_outputs.py` | LaTeX tables and 300 DPI figures for the primary datasets |

## Setup
```
conda create -n outliers python=3.10
conda activate outliers
pip install -r requirements.txt
```

## Data (not included: please download from the original sources and check each licence)
Place files in a `data/` folder:
- `sensor-fault-detection.csv` - Kaggle "Sensor Fault Detection" (Schneider Electric); separator `;`
- `Faults.csv` - UCI Steel Plates Faults (tab-separated, no header)
- `secom.data`, `secom_labels.data` - UCI SECOM
- `ECG5000_TRAIN.txt`, `ECG5000_TEST.txt` - UCR archive, ECG5000
- `data/extra/*.npz` - ADBench "Classical" datasets: breastw, cardio, Ionosphere, Pima, satellite, thyroid, vowels (arrays `X`, `y`; `y = 1` = anomaly)

## Run order
```
python run_experiments.py --data data --out results --seeds 10
python run_experiments.py --data data --out results_ecg5 --seeds 10 --quick --ecg-rate 0.05
python make_outputs.py --results results --extra-results results_ecg5 --out paper_assets
python run_benchmarks.py --seeds 10 --anom-rate 0.05 --out results_bench5 --assets paper_assets_bench5   # main benchmark analysis
python run_benchmarks.py --seeds 10                                                                       # sensitivity: native class balance
```
All random seeds are fixed (0-9), so reruns reproduce the same numbers on the same library versions.

## Notes
- Steel Plates anomalies are the rare fault classes (Dirtiness, Stains) versus the large classes (Bumps, K_Scatch, Other_Faults); change with `--steel-anom` / `--steel-normal`.
- Sensor anomalies are injected into the held-out last 20 % of the series; results depend on the fault types chosen.
- `data/extra` is ignored by `run_experiments.py` unless `--include-extra` is passed.

## Citation
I will add the paper reference and DOI after publication.

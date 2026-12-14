# BLN-Net — Edge-IIoTset

Modular pipeline for loading and preprocessing the **Edge-IIoTset** dataset, training tabular classifiers (`DNN`, `MLP`, `RF`, `RL`, `KNN`, `DT`, `SVC`), latent privatization with **BLN (`DP-ALN Tabular`)**, **MIA** (*Membership Inference Attack*) auditing, and class-conditional **GMM** latent space synthesis.

> **Important note about plots (`results/`):** the `results/` directory is listed in [`.gitignore`](./.gitignore) and is **not version-controlled**. The plotting scripts ([`plot_mia.py`](./plot_mia.py) and [`plot_wasserstein.py`](./plot_wasserstein.py) with `--from-csv`) **only work after running the corresponding experiments** so the `.csv` files inside `results/` exist.

---

## 1. Installing `uv` and Dependencies

### Install `uv`

- **Windows (PowerShell):**
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
- **Linux / macOS:**
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

### Sync project dependencies

From the repository root:
```bash
uv sync
```

*(Windows note: if `.venv\Scripts\python.exe` is blocked by Application Control, run `deactivate` first and execute scripts with `uv run --no-project --python "$env:LOCALAPPDATA\Microsoft\WindowsApps\python.exe" <script.py> ...`.)*

---

## 2. Project Entry Points

- [`main.py`](./main.py): downloads, cleans, and inspects Edge-IIoTset (`ml` or `dnn`) across `2`, `6`, or `15` class profiles.
- [`train.py`](./train.py): baseline training pipeline (without BLN) featuring stratified splitting, `QuantileTransformer`, automatic feature selection, hybrid balancing, and evaluation across all 7 models (`results/metrics_summary.csv`).
- [`run_bln_mia.py`](./run_bln_mia.py): trains the **automatic BLN** (`AdaptiveLearnedNoise`), extracts privatized latents, and evaluates utility + **MIA** on both the encoder and the 7 downstream models (`results/bln_mia/pareto_summary.csv`).
- [`run_synthetic_mia.py`](./run_synthetic_mia.py): fits the **Conditional GMM** on BLN privatized latents, samples balanced synthetic latents, and evaluates **TSTR**, **MIA**, **DCR**, and **Wasserstein** (`results/synthetic_bln/synthetic_summary.csv`).
- [`plot_mia.py`](./plot_mia.py): generates `MIA AUC` bar charts from CSV files saved in `results/bln_mia/` or `results/synthetic_bln/`.
- [`plot_wasserstein.py`](./plot_wasserstein.py): computes and plots per-class Wasserstein distance (`results/synthetic_bln/plots/wasserstein_bars_overview.png`).

---

## 3. Running the Full Experiments

Replace `uv run` with `uv run --no-project --python "$env:LOCALAPPDATA\Microsoft\WindowsApps\python.exe"` in PowerShell if your machine blocks `.venv`.

### A) Data inspection (`ML` or `DNN`)
```bash
uv run main.py --dataset ml --classes 6
```

### B) Baseline training without BLN (`2`, `6`, and `15` classes)
```powershell
foreach ($c in 2, 6, 15) { uv run train.py --dataset ml --classes $c }
```

### C) Automatic BLN + MIA audit (`2`, `6`, and `15` classes)
```powershell
foreach ($c in 2, 6, 15) { uv run run_bln_mia.py --dataset ml --classes $c }
```
*(Optional: add `--include-baseline` to also evaluate without BLN on the same split, or `--sweep` to sweep `B = 0.25 1 4 16 64`.)*

### D) Synthetic Latent Space (GMM over BLN) + TSTR + MIA (`2`, `6`, and `15` classes)
```powershell
foreach ($c in 2, 6, 15) { uv run run_synthetic_mia.py --dataset ml --classes $c }
```

*(To run on the full `DNN-EdgeIIoT-dataset.csv` version, replace `--dataset ml` with `--dataset dnn`.)*

---

## 4. Generating Plots (requires `results/` to be populated)

Make sure you have executed the experiments in sections **C** and **D** before running the plotting scripts:

- **MIA AUC bar charts (Automatic BLN):**
  ```bash
  uv run plot_mia.py --show
  ```
- **MIA AUC bar charts (Synthetic GMM Latent Space):**
  ```bash
  uv run plot_mia.py --input results/synthetic_bln/synthetic_summary.csv --output-dir results/synthetic_bln/plots --show
  ```
- **Per-class Wasserstein Distance chart:**
  ```bash
  # Computes from scratch (or add --from-csv if results/synthetic_bln/wasserstein_per_class.csv already exists)
  uv run plot_wasserstein.py --show
  ```
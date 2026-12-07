# Predicting Engine Remaining Useful Life Using Recurrent Neural Networks

Empirical study of sequence-to-one recurrent architectures (Elman RNN, GRU, and LSTM) on the NASA C-MAPSS FD001 turbofan degradation dataset.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Pipeline

1. **Preprocess & sanity-check data**
   ```bash
   python data/preprocess_data.py
   ```
2. **Validation-only hyperparameter check** (uses only the 80/20 engine split from `train_FD001.txt`)
   ```bash
   python tune.py --workers 6 --threads 1
   ```
3. **Train all 12 configurations across 5 random seeds (60 runs)**
   ```bash
   python train.py --workers 6 --threads 1
   ```
4. **Evaluate checkpoints on the held-out test set**
   ```bash
   python evaluate.py
   ```
5. **Generate vector PDF figures**
   ```bash
   python plot_results.py
   ```

## Outputs

- `checkpoints/` — trained model checkpoints and per-epoch histories (ignored by git)
- `results/` — validation tuning logs, per-run and aggregated test metrics, per-engine test predictions, and RUL-regime error breakdowns
- `figures/` — vector PDF plots (`cell_window_comparison.pdf`, `rul_cap_study.pdf`, `error_analysis.pdf`, `sample_trajectories.pdf`, `compute_and_learning.pdf`)

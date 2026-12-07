# Predicting Engine Remaining Useful Life Using Recurrent Neural Networks


## Introduction

We build a **sequence-to-one recurrent neural network** that estimates the Remaining Useful Life (RUL) of an aircraft turbofan engine: the number of operating cycles it has left before failure. The input is a window of the last 30 operating cycles of readings from 14 engine sensors, and the output is a single number, the estimated RUL in cycles at the end of that window.

The model is two stacked recurrent layers followed by a small fully connected head. We deliberately keep it simple and study three design choices on the NASA C-MAPSS FD001 benchmark:

- **(A) Recurrent cell:** Elman RNN, GRU, or LSTM (plus a wider Elman RNN to separate cell type from parameter count).
- **(B) Window length:** W = 10, 20, or 30 cycles.
- **(C) RUL target cap:** R_max = 100, 125, or 150 cycles.

That gives 12 configurations, each trained with 5 random seeds (60 runs). The default, and the model we treat as our final model, is the **LSTM with 64 hidden units, W = 30, and R_max = 125**. It reaches a test RMSE of **14.70 ± 0.39 cycles**, in line with the 14.53 reported for a plain LSTM in the literature.

## Model

### Architecture and forward pass

![Model architecture](figures/readme/architecture.png)

For a batch of B windows, the forward pass (`model.py`) is:

1. **Input.** A tensor of shape (B, 30, 14): 30 consecutive cycles, each a vector of 14 min-max normalized sensor readings.
2. **Recurrent layer 1.** The window is processed one cycle at a time, in time order. At each cycle the cell combines the current sensor vector with its own previous state and produces a new 64-dimensional hidden vector. For the LSTM, the state also includes a 64-dimensional memory vector controlled by input, forget, and output gates. All states start at zero for every window.
3. **Dropout** (p = 0.2, training only) on layer 1's hidden vectors.
4. **Recurrent layer 2.** Same computation, but its input at each cycle is layer 1's hidden vector for that cycle. It has its own parameters.
5. **Select the final state.** Only layer 2's hidden vector at the last cycle is kept, shape (B, 64). It summarizes the whole window.
6. **Regression head.** Linear 64 → 32, ReLU, Linear 32 → 1, giving a normalized prediction ẑ of shape (B,).
7. **Rescale.** The RUL estimate in cycles is ŷ = R_max · ẑ. Training minimizes the mean squared error between ẑ and the normalized target z = y / R_max.

Because the same cell parameters are reused at every cycle, the parameter count does not depend on the window length.

### Parameter count

The default LSTM has **55,873** trainable parameters (counted by `count_parameters` in `train.py` and matched by hand below). Each LSTM layer has four sets of weights (input gate, forget gate, cell candidate, output gate), and each set has input weights, hidden-to-hidden weights, and two bias vectors (PyTorch keeps separate input and hidden biases).

| Component | Where the parameters come from | Count |
|---|---|---:|
| LSTM layer 1 | 4 × (14×64 input weights + 64×64 recurrent weights + 64 + 64 biases) | 20,480 |
| LSTM layer 2 | 4 × (64×64 input weights + 64×64 recurrent weights + 64 + 64 biases) | 33,280 |
| Head, first linear layer | 64×32 weights + 32 biases | 2,080 |
| Head, output layer | 32×1 weights + 1 bias | 33 |
| **Total** | | **55,873** |

The other cells differ only in the number of gate weight sets: a GRU has three and an Elman RNN has one.

| Model | Recurrent layers | Head | Total |
|---|---:|---:|---:|
| Elman RNN, H = 64 | 5,120 + 8,320 | 2,113 | 15,553 |
| GRU, H = 64 | 15,360 + 24,960 | 2,113 | 42,433 |
| LSTM, H = 64 | 20,480 + 33,280 | 2,113 | 55,873 |
| Elman RNN, H = 128 | 18,432 + 33,024 | 4,161 | 55,617 |

### Two examples from the test set

Each test engine is scored once, at its last observed cycle. The plots below also show the model's prediction at every earlier cycle of the same engine, to show how the estimate evolves. Predictions are the mean over the five seeds of the default LSTM.

![Successful and unsuccessful test examples](figures/readme/test_examples.png)

- **Successful: test engine 70.** True RUL 94 cycles, predicted 94.2 (individual seeds range from 89.1 to 98.7). Early in the engine's life the prediction sits at the cap of 125, as intended. Once degradation becomes visible in the sensors, the prediction starts to fall and follows the true RUL down.
- **Unsuccessful: test engine 67.** True RUL 77 cycles, predicted 119.7, which is 42.7 cycles too late. This is the worst engine in the test set under the NASA score. Only 71 cycles of this engine are observed, and the model predicts "healthy, near the cap" the whole time: the sensors do not yet show the degradation pattern the model learned, even though the engine's true RUL is below the cap for the entire observed period. All five seeds agree (116.6 to 122.9), so this is a systematic error, not seed noise. It is also the dangerous direction, since it overestimates remaining life.

## Data

### Source

We use the **FD001 subset of NASA's C-MAPSS turbofan engine degradation dataset** (Saxena et al., 2008), a physics-based simulation of engines run until failure. FD001 has one operating condition (sea level) and one fault mode (high-pressure compressor degradation). The raw files are in `data/raw/`:

- `train_FD001.txt`: 100 engines, each recorded from a healthy state until failure.
- `test_FD001.txt`: 100 different engines, each cut off at some point before failure.
- `RUL_FD001.txt`: the true RUL at the last recorded cycle of each test engine.

Each row is one operating cycle of one engine: engine id, cycle number, 3 operational settings, and 21 sensor readings (temperatures, pressures, spool speeds, and so on) with simulated sensor noise.

### Summary statistics

| Quantity | Count | Min | Median | Mean | Max | Std |
|---|---:|---:|---:|---:|---:|---:|
| Training engine length (cycles to failure) | 100 | 128 | 199 | 206.3 | 362 | 46.3 |
| Test engine length (observed cycles) | 100 | 31 | 133.5 | 131.0 | 303 | 53.6 |
| Test true RUL at last cycle (uncapped) | 100 | 7 | 86 | 75.5 | 145 | 41.8 |
| Training window target (capped at 125) | 14,070 | 0 | 87 | 80.3 | 125 | 41.8 |
| Validation window target (capped at 125) | 3,661 | 0 | 91 | 82.0 | 125 | 41.8 |

Other facts that help interpret the results:

- The training file has 20,631 rows and the test file has 13,096 rows.
- With W = 30, there are 14,070 training windows, 3,661 validation windows, and 100 test windows (one per test engine).
- About 30% of training targets sit exactly at the cap of 125, so "healthy" is the single most common label.
- 33 test engines have a true RUL above 100 and 11 have a true RUL above 125. A model trained with a cap cannot predict those values correctly, which sets a floor on the test error (see Results).
- The shortest test engine has 31 cycles, so a 30-cycle window always fits and no padding is needed.

These statistics are written to `results/data_summary.csv` by `readme_assets.py`.

### Transformations

All preprocessing is in `data/preprocess_data.py`. We do not use data augmentation.

1. **Drop uninformative columns.** Sensors 1, 5, 10, 16, 18, and 19 are constant in FD001 and sensor 6 takes only two values, so they are removed. The three operational settings are also removed because FD001 has a single operating condition. This leaves 14 sensors.
2. **RUL target with a cap.** For training engines, RUL at cycle t is (last cycle − t). We cap it at R_max = 125 by default, so the target is flat at 125 while the engine is healthy and then decreases linearly to 0 at failure. Early in life the sensors carry almost no degradation signal, so asking the model to distinguish RUL 250 from RUL 200 would mostly teach it noise.
3. **Min-max normalization.** Each sensor is scaled to [0, 1] using the minimum and maximum from the 80 fitting engines only. Validation and test values can fall slightly outside [0, 1]; they are not clipped.
4. **Sliding windows.** Every run of W consecutive cycles within one engine becomes one sample of shape (W, 14), labelled with the capped RUL at its final cycle. Windows never cross engine boundaries.
5. **Target scaling.** The network is trained on z = y / R_max, which lies in [0, 1] for every cap.

### Train, validation, and test split

- **Split by engine, not by window.** Of the 100 training engines, 80 are used to fit the model and 20 are held out for validation (chosen at random with a fixed split seed of 42). Neighbouring windows from the same engine overlap in 29 of 30 cycles, so a random split over windows would put near-copies of training samples into validation and make validation error look far too good.
- **Normalization statistics** come from the 80 fitting engines only, so nothing about validation or test engines leaks into the inputs.
- **Test set.** The 100 engines in `test_FD001.txt` are never used for training, early stopping, or hyperparameter choices. Each contributes exactly one window (its last 30 cycles), scored against the **uncapped** true RUL from `RUL_FD001.txt`.
- **Validation labels are capped; test labels are not.** This matters when comparing caps and is discussed under hyperparameter tuning.

## Training

All models are trained with Adam (learning rate 1e-3, batch size 64), mean squared error on the normalized target, dropout 0.2 between the recurrent layers, and gradient clipping at norm 1.0. Training runs for at most 100 epochs and stops once the validation loss has not improved for 10 epochs; the weights from the best validation epoch are kept.

### Training curve of the final model

![Training curve of the default LSTM](figures/readme/training_curve.png)

The curves show the default LSTM for all five seeds. Training loss drops quickly in the first few epochs and then decreases slowly. Validation loss follows it with more noise and flattens after roughly 30 to 40 epochs, while training loss keeps going down, which is the start of overfitting. Early stopping selects the checkpoint at the marked epoch (between epoch 14 and 49 depending on the seed, 34.6 on average). Validation RMSE at the selected checkpoints is 13.25 ± 0.36 cycles.

### Hyperparameter tuning

We tuned in two stages, and **every decision used only the 20 validation engines**.

**Stage 1: optimizer and regularization settings** (`tune.py`). Starting from the default LSTM, we changed one setting at a time and trained each candidate with 3 seeds.

| Candidate | Learning rate | Dropout | Batch size | Patience | Validation RMSE (cycles) |
|---|---:|---:|---:|---:|---:|
| default | 1e-3 | 0.2 | 64 | 10 | 13.34 ± 0.48 |
| lower learning rate | 5e-4 | 0.2 | 64 | 10 | 13.50 ± 0.09 |
| higher learning rate | 2e-3 | 0.2 | 64 | 10 | 12.83 ± 0.45 |
| less dropout | 1e-3 | 0.1 | 64 | 10 | 13.15 ± 0.16 |
| more dropout | 1e-3 | 0.3 | 64 | 10 | 13.15 ± 0.27 |
| smaller batch | 1e-3 | 0.2 | 32 | 10 | 13.33 ± 0.64 |
| larger batch | 1e-3 | 0.2 | 128 | 10 | 13.47 ± 0.24 |
| more patience | 1e-3 | 0.2 | 64 | 15 | 13.04 ± 0.35 |

All eight candidates land between 12.8 and 13.5 cycles, and the gaps between them are about the size of the seed-to-seed standard deviation. The higher learning rate has the lowest mean, but its advantage over the default is roughly one standard deviation with only three seeds. We therefore kept the default settings for all 60 runs instead of chasing a difference we could not distinguish from noise.

**Stage 2: design choices** (`train.py`). The validation results for the configurations at R_max = 125, 5 seeds each:

| Choice | Setting | Validation RMSE (cycles) | Test RMSE (cycles) |
|---|---|---:|---:|
| Window length (LSTM) | W = 10 | 17.45 ± 0.11 | 19.15 ± 0.08 |
| | W = 20 | 15.19 ± 0.15 | 17.23 ± 0.27 |
| | **W = 30** | **13.25 ± 0.36** | **14.70 ± 0.39** |
| Cell at W = 30 | Elman RNN, H = 64 | 13.24 ± 0.41 | 14.50 ± 0.41 |
| | GRU, H = 64 | 13.18 ± 0.19 | 14.56 ± 0.13 |
| | LSTM, H = 64 | 13.25 ± 0.36 | 14.70 ± 0.39 |
| | Elman RNN, H = 128 | 13.52 ± 0.50 | 14.52 ± 0.85 |

Validation RMSE for W = 10 and W = 20 is computed only on windows ending at cycle 30 or later, so that all three window lengths are scored on the same set of cycles.

- **Window length:** validation clearly prefers W = 30, and the test set agrees.
- **Cell type:** on validation the four models at W = 30 are within noise of each other, and the test set agrees. We kept the LSTM from the proposal as the default; validation gives no reason to prefer another cell.
- **RUL cap: validation RMSE cannot choose it.** Validation RMSE is 9.26, 13.25, and 18.02 for caps of 100, 125, and 150, which seems to favour 100. But validation labels are capped at the same value the model was trained with, so a lower cap simply makes the validation task easier: there is less range to be wrong about. On the uncapped test labels the cap of 100 is clearly worse (17.20 against 14.70). The cap has to be judged against uncapped RUL, which is why we analyse it on the test set by RUL range in Results and treat R_max = 125 as the default from the proposal, not as a value selected by validation.

## Results

### Evaluation measures

For test engine i, let d_i = (predicted RUL) − (true RUL) in cycles, measured at the engine's last observed cycle against the uncapped label.

- **RMSE** = sqrt(mean of d_i²). Lower is better. It is in cycles and treats early and late errors the same.
- **NASA score** S = sum over engines of s_i, where s_i = exp(−d_i / 13) − 1 if the prediction is early (d_i < 0) and s_i = exp(d_i / 10) − 1 if it is late (d_i ≥ 0). Lower is better. It grows exponentially with the error and penalizes late predictions more, because overestimating remaining life is the dangerous mistake. A few badly wrong engines can dominate it.

We report mean ± standard deviation over 5 seeds.

### Quantitative results

**All 12 configurations** (`results/summary.csv`):

| Cell | H | W | R_max | Parameters | Test RMSE | Test NASA score | Training time per run (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Elman RNN | 64 | 10 | 125 | 15,553 | 19.01 ± 0.55 | 1222 ± 262 | 58 |
| Elman RNN | 64 | 20 | 125 | 15,553 | 16.66 ± 0.41 | 643 ± 115 | 153 |
| Elman RNN | 64 | 30 | 125 | 15,553 | 14.50 ± 0.41 | 333 ± 27 | 158 |
| GRU | 64 | 10 | 125 | 42,433 | 19.12 ± 0.50 | 1329 ± 230 | 121 |
| GRU | 64 | 20 | 125 | 42,433 | 17.01 ± 0.33 | 677 ± 114 | 335 |
| GRU | 64 | 30 | 125 | 42,433 | 14.56 ± 0.13 | 357 ± 15 | 336 |
| LSTM | 64 | 10 | 125 | 55,873 | 19.15 ± 0.08 | 1415 ± 116 | 99 |
| LSTM | 64 | 20 | 125 | 55,873 | 17.23 ± 0.27 | 782 ± 74 | 225 |
| **LSTM (default)** | **64** | **30** | **125** | **55,873** | **14.70 ± 0.39** | **374 ± 58** | **303** |
| Elman RNN | 128 | 30 | 125 | 55,617 | 14.52 ± 0.85 | 335 ± 62 | 294 |
| LSTM | 64 | 30 | 100 | 55,873 | 17.20 ± 0.14 | 376 ± 8 | 307 |
| LSTM | 64 | 30 | 150 | 55,873 | 18.27 ± 0.45 | 978 ± 157 | 245 |

Training times are wall-clock on a CPU and depend on the machine and on how many runs share it, so they are only a rough guide to relative cost.

![Cell type and window length](figures/readme/cell_window_comparison.png)

**Baselines and reference points** at W = 30 and R_max = 125. The non-recurrent baselines (`baselines.py`, `results/baselines.csv`) use exactly the same split, target, and test protocol as the recurrent models. The published numbers are test RMSE on FD001 as reported in the cited papers.

| Model | Parameters | Test RMSE | Test NASA score |
|---|---:|---:|---:|
| Constant: mean training target (80.3 cycles) | 1 | 41.83 | 18,228 |
| Linear regression on the final cycle's 14 sensors | 15 | 21.60 | 1,064 |
| Ridge regression on the flattened window (420 inputs) | 421 | 17.09 | 464 |
| Fully connected network on the flattened window (420-128-32-1) | 58,049 | 15.25 ± 0.29 | 383 ± 32 |
| **Our default LSTM** | 55,873 | **14.70 ± 0.39** | **374 ± 58** |
| Our default LSTM, 5 seeds averaged | 5 × 55,873 | 14.44 | 349 |
| Published: standard LSTM (Tang, 2026) | | 14.53 | |
| Published: CAELSTM (Elsherif et al., 2025) | | 14.44 | |
| Published: Transformer + LSTM (Chen, 2024) | | 13.14 | |
| Published: GAN + CNN-LSTM (Tang, 2026) | | 12.15 | |

Averaging the predictions of the five seeds (`results/seed_ensemble.csv`) improves every configuration slightly; for the default LSTM, RMSE goes from 14.70 to 14.44 and the NASA score from 374 to 349.

**Findings on the three design choices:**

- **(B) Window length matters most.** Going from W = 10 to 30 lowers test RMSE from about 19.1 to 14.7 and cuts the NASA score by almost a factor of four, for every cell type. We expected diminishing returns, but for the LSTM the improvement from 20 to 30 (about 2.5 cycles) is at least as large as from 10 to 20 (about 1.9), so the benefit has not levelled off within the range we tested.
- **(A) Cell type barely matters.** At W = 30 the Elman RNN, GRU, LSTM, and wide Elman RNN all score between 14.5 and 14.7, well inside each other's standard deviations. We expected gated cells to pull ahead as windows got longer because of vanishing gradients in the Elman RNN. That did not happen: the Elman RNN with 15,553 parameters matches the LSTM with 55,873 and trains in about half the time. A 30-step window is apparently short enough for a plain RNN to carry the needed information.
- **(C) The cap of 125 gives the best RMSE**, as we expected. On the NASA score, 100 and 125 are tied (376 against 374) and 150 is much worse (978).

![RUL cap study](figures/readme/rul_cap_study.png)

The cap trades one kind of error for another (`results/cap_regime_errors.csv`, mean signed error of the LSTM in cycles, by true RUL range):

| True RUL of test engine | Engines | R_max = 100 | R_max = 125 | R_max = 150 |
|---|---:|---:|---:|---:|
| 50 or less | 33 | +0.9 | +1.1 | +1.4 |
| 51 to 100 | 34 | +2.5 | +9.6 | +16.2 |
| 101 to 125 | 22 | −16.4 | +0.2 | +12.1 |
| above 125 | 11 | −37.1 | −20.8 | −9.2 |

A low cap makes the model underestimate every healthy engine, because it is never trained to output more than the cap. A high cap removes that ceiling, but the model then has to tell apart healthy engines whose sensors look almost the same, and it overestimates mid-life engines by 12 to 16 cycles, which the NASA score punishes heavily.

### Qualitative results

![Error analysis for the default LSTM](figures/readme/error_analysis.png)

- **Accurate near failure, where it matters most.** For the 33 test engines with 50 cycles or less remaining, the default LSTM's RMSE is 4.7 cycles with almost no bias. Degradation is clearly visible in the sensors by then.
- **Least accurate in mid-life.** For engines with 51 to 100 cycles remaining, RMSE is 19.2 and the model overestimates by 9.6 cycles on average. These engines have only just started to degrade, and the model often still reports them as nearly healthy (engine 67 above is the extreme case). This range produces 266 of the 374 NASA points.
- **Cannot see beyond the cap.** For the 11 engines with true RUL above 125, the model underestimates by 20.8 cycles on average, since its output saturates near 125. This is by design, and it errs on the safe side.
- **More late than early predictions.** With the seed-averaged prediction, 61 of 100 engines are predicted late, and late predictions account for 72% of the NASA score. Five engines alone contribute 45% of it.
- **Typical error size.** With the seed-averaged prediction, 60 of 100 engines are within 10 cycles of the truth, 81 are within 20, and 5 are off by more than 30.

![Predictions along four test engines](figures/readme/sample_trajectories.png)

![Compute cost and validation convergence](figures/readme/compute_and_learning.png)

### Did the method perform reasonably?

We believe it did, for four reasons.

1. **It matches the published result for the same kind of model.** Our plain LSTM scores 14.70 ± 0.39 and Tang (2026) reports 14.53 for a standard LSTM on FD001; the published number is within one standard deviation of ours. Our GRU (14.56) and Elman RNN (14.50) are equally close, and CAELSTM at 14.44, which adds a convolutional autoencoder and attention, is not meaningfully better. The more complex published hybrids are 1.5 to 2.5 cycles better (13.14 and 12.15), which is the price of our simpler architecture.
2. **It beats simple baselines by a wide margin, and each step up in model class helps.** Always predicting the average gives 41.8. A linear model on the latest sensor readings gives 21.6, so the sensors carry real signal. A linear model on the whole window gives 17.1, so history matters. Nonlinear models on the window reach about 15.
3. **Much of the remaining error comes from the problem, not the model.** Because the model is trained with a cap of 125 but tested on uncapped labels, even a model that predicted the capped target perfectly would score an RMSE of 3.7. The rest of the error is concentrated in mid-life engines, where sensor readings are noisy and the degradation trend is weak; training engines last anywhere from 128 to 362 cycles, so engines with similar early readings can have very different lifetimes. With only 80 fitting engines, there is limited data to learn that variation from.
4. **Errors behave sensibly.** The model is most accurate close to failure and conservative for very healthy engines.

Two results temper this. First, **recurrence adds only a little over a fully connected network on the same window**: 14.70 against 15.25 on test RMSE, and 374 against 383 on the NASA score, where the difference is well within seed noise. The recurrent models are clearly better on validation (13.25 against 14.81), so the advantage is real but modest. On a 30-cycle window with one operating condition, most of the benefit comes from seeing the window at all, not from how it is processed. Second, **the model's main weakness is the dangerous direction**: it overestimates mid-life engines, and those late predictions dominate the NASA score. Our hypothesis is that the capped target is the cause. During the flat part of the target the model is rewarded for answering "125" whenever the sensors look healthy, and an engine that degrades more slowly or later than average keeps looking healthy after its true RUL has started to fall. Lowering the cap to 100 reduces this bias (+2.5 instead of +9.6 for engines with 51 to 100 cycles left) but makes healthy engines much worse, so it does not improve the overall score.

## Ethical Considerations

**A use that could cause harm.** An RUL estimate is meant to help decide when to take an engine out of service. If an operator used this model's output to postpone an inspection or overhaul, a late prediction could keep a deteriorating engine flying. Our results show this is not hypothetical: the model overestimates remaining life for most test engines, and in the worst case by 43 cycles with all five seeds agreeing. There is also a commercial incentive to trust optimistic estimates, since delaying maintenance saves money. Errors in the other direction cost money and downtime but not safety, which is why we report the asymmetric NASA score and not only RMSE.

**Limitations of the model.**

- It gives a single number with no uncertainty. The spread across seeds is small even when the prediction is badly wrong (engine 67), so agreement between models is not a sign of correctness.
- It is trained to output at most 125 cycles, so it cannot be used to rank or schedule healthy engines.
- It only sees the last 30 cycles and knows nothing about maintenance history, flight conditions, or the engine's age.
- It will return a confident-looking estimate for any input, including engines or conditions it was never trained on.

**Limitations of the data.**

- The data is simulated. No real engine, sensor fault, or maintenance event is in it, and we have not tested the model on real engine data.
- FD001 has one operating condition and one fault mode. Real engines fly under many conditions and fail in many ways, and we did not evaluate on the other C-MAPSS subsets.
- There are only 100 training engines, all run to failure. Real fleets are maintained before failure, so run-to-failure data is rare and the model's training distribution does not match how engines are actually operated.

For these reasons the model should be treated as a study of modelling choices, not as a maintenance tool. Any real use would need validation on real engines across operating conditions, calibrated uncertainty, ongoing monitoring, and a qualified person making the final decision with established maintenance procedures taking precedence.

## Reproducing the results

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Pipeline

1. **Preprocess and sanity-check the data**
   ```bash
   python data/preprocess_data.py
   ```
2. **Validation-only hyperparameter check** (uses only the 80/20 engine split from `train_FD001.txt`)
   ```bash
   python tune.py --workers 6 --threads 1
   ```
3. **Train all 12 configurations with 5 random seeds (60 runs)**
   ```bash
   python train.py --workers 6 --threads 1
   ```
4. **Evaluate checkpoints on the held-out test set**
   ```bash
   python evaluate.py
   ```
5. **Train and evaluate the non-recurrent baselines**
   ```bash
   python baselines.py
   ```
6. **Generate the vector PDF figures**
   ```bash
   python plot_results.py
   ```
7. **Generate the README figures and tables**
   ```bash
   python readme_assets.py
   ```

Seeds are fixed, but results are not bit-for-bit identical across machines, PyTorch versions, or thread counts. Expect differences of a few tenths of a cycle in RMSE, which is within the seed-to-seed standard deviation.

### Outputs

- `checkpoints/`: trained model checkpoints and per-epoch histories (ignored by git)
- `results/`: validation tuning logs, per-run and aggregated test metrics, per-engine test predictions, RUL-range error breakdowns, baseline results, seed-ensemble results, and data summary statistics
- `figures/`: vector PDF plots
- `figures/readme/`: PNG figures used in this README

## Authors

| Name | Contribution |
|---|---|
| Abdullah Safi | |
| Ramin Riaz | |
| Sam Richer | |
| William Constantin | |

## References

- X. Chen. A novel transformer-based DL model enhanced by position-sensitive attention and gated hierarchical LSTM for aero-engine RUL prediction. *Scientific Reports*, 14(1):10061, 2024.
- S. M. Elsherif, B. Hafiz, M. A. Makhlouf, and O. Farouk. A deep learning-based prognostic approach for predicting turbofan engine degradation and remaining useful life. *Scientific Reports*, 15(1):26251, 2025.
- A. Saxena, K. Goebel, D. Simon, and N. Eklund. Damage propagation modeling for aircraft engine run-to-failure simulation. In *Proceedings of the 1st International Conference on Prognostics and Health Management (PHM08)*, 2008.
- D. Tang. A deep learning framework for remaining useful life prediction of turbofan engines with partial sensor failure. *PLoS One*, 21(4):e0347312, 2026.

# Ghost Channel v2 — DEV Feature Reconstruction & Conformal Bounds (`ml/reconstruct.py`)

> **Honesty & Scope Disclosure:** Evaluated strictly on **DEV runs (`n = 799` windows across `9` non-empty runs of Kaggle `imi_vm20i`, CC BY 4.0)**. Sealed outer test runs (`dataset4`, `dataset5`) remain untouched. Reconstruction produces a **temporary, uncertainty-bounded estimate of per-modality window feature vectors** (vibration: `30`, acoustic: `84`, power: `8`; `context` and `forbidden` columns skipped) — **never raw waveforms**, and **never presented as observed data** (`observed=false`, `inferred=true`).

---

## 1. Study Design & Strict Adoption Criterion

For each physical modality $m \in \{\text{vibration}, \text{acoustic}, \text{power}\}$ and held-out DEV run:
- **Inputs:**
  - `(a)` Concurrent features of the other two healthy modalities $x_{-m}(t)$.
  - `(b)` Target modality's own last $K \in \{3, 5, 10\}$ healthy windows in the same run prior to a masked gap $g \in \{1, 5, 10, 25\}$, with $K$ chosen by inner nested Leave-One-Run-Out CV on training runs (`K=10` vibration, `K=5` acoustic, `K=10` power).
- **Simple Baselines:** `last_healthy_value`, `running_mean_history` (last $K$ healthy windows), `cross_run_mean` (train-fold mean).
- **Learned Candidates:** `ridge_cross_modal`, `pls_cross_modal`, causal `ar1_history`, `exp_smoothing_history`, and inner-OOF `stacked_blend` (`ridge_cross_modal` + `ar1_history`).
- **Pre-Registered Adoption Rule:** Adopt `stacked_blend` **only** if it beats the best simple baseline on Leave-One-Run-Out normalized RMSE (`nRMSE`) with a **1,000-replicate run-cluster bootstrap 95% CI excluding zero**. Otherwise, reject `stacked_blend` and adopt the best simple baseline paired with **split-conformal 90% prediction intervals** from training-fold out-of-fold residuals.

---

## 2. Leave-One-Run-Out DEV Results (`ml/results/reconstruction_dev.json`)

| Modality | Best Simple Baseline | `running_mean_history` nRMSE `[95% CI]` / R² | `ridge_cross_modal` nRMSE / R² | `pls_cross_modal` nRMSE / R² | `stacked_blend` nRMSE `[95% CI]` / R² | Stacked Δ nRMSE `95% CI` vs Best Base | Outcome |
|---|---|---:|---:|---:|---:|---|---|
| **Vibration** (`K=10`) | `running_mean_history` | **`0.7299`** `[0.4971, 1.0081]` / `0.4381` | `1.0601` / `-0.2021` | `1.0021` / `-0.0199` | `0.7886` `[0.5755, 1.0746]` / `0.3529` | `-0.0638` `[-0.1500, +0.0072]` (overlaps 0) | **Rejected `stacked_blend`; adopted `running_mean_history` + conformal 90%** |
| **Acoustic** (`K=5`) | `running_mean_history` | **`0.6487`** `[0.5262, 0.7364]` / `0.5584` | `1.1756` / `-0.4661` | `1.0414` / `-0.1143` | `0.6249` `[0.5409, 0.7404]` / `0.5960` | `+0.0171` `[-0.0634, +0.0878]` (overlaps 0) | **Rejected `stacked_blend`; adopted `running_mean_history` + conformal 90%** |
| **Power** (`K=10`) | `running_mean_history` | **`0.7882`** `[0.5678, 0.9343]` / `0.3341` | `1.2242` / `-0.5098` | `1.1251` / `-0.2783` | `0.8288` `[0.6270, 0.9809]` / `0.2737` | `-0.0417` `[-0.0831, +0.0032]` (overlaps 0) | **Rejected `stacked_blend`; adopted `running_mean_history` + conformal 90%** |

> **Adopted Global Runtime Method (`global_runtime_method`):** `history_hold_conformal` (`running_mean_history` with per-modality `K` and split-conformal 90% intervals, `ANY_STACKED = False`). Cross-modal `Ridge` and `PLS` produce negative pooled $R^2$ (`-0.0199` to `-0.5098`) on unseen runs because cross-run machine/tool shift dominates cross-sensor correlations.

---

## 3. Split-Conformal 90% Interval Coverage & Cross-Run Shift Caveat

| Modality (`running_mean_history`) | Target Coverage | Empirical Coverage (DEV LORO `g=1`) | Mean Norm Width (`2q / σ`) | Lowest Per-Run Coverage (Shift Caveat) |
|---|---:|---:|---:|---|
| **Vibration** (`30` features) | `0.9000` | **`0.8818`** | `1.8772` | `dataset16`: `0.6984`, `dataset18`: `0.7026`, `dataset17`: `0.7089` *(cross-run accelerometer variance exceeds training residual quantiles)* |
| **Acoustic** (`84` features) | `0.9000` | **`0.8918`** | `2.1683` | `dataset18`: `0.7711`, `dataset17`: `0.7968`, `dataset16`: `0.8036` |
| **Power** (`8` features) | `0.9000` | **`0.8914`** | `2.3933` | `dataset27`: `0.8163`, `dataset18`: `0.8173`, `dataset16`: `0.8293` |

---

## 4. Error vs. Gap Length (`g ∈ {1, 5, 10, 25}` Windows, Adopted `running_mean_history`)

| Gap Length `g` | Eval Windows | Vibration nRMSE / R² | Acoustic nRMSE / R² | Power nRMSE / R² |
|---:|---:|---:|---:|---:|
| **`1`** | `790` | `0.7241` / `0.4490` | `0.6417` / `0.5665` | `0.7862` / `0.3374` |
| **`5`** | `754` | `0.7683` / `0.3969` | `0.7354` / `0.4389` | `0.8337` / `0.1251` |
| **`10`** | `709` | `0.7984` / `0.3536` | `0.8414` / `0.2676` | `0.8674` / `0.0831` |
| **`25`** | `596` | `0.6966` / `0.2522` | `0.9642` / `-0.0013` | `0.8930` / `-0.0894` |

*(Across gaps `1 -> 25`, acoustic $R^2$ drops `0.5665 -> -0.0013` and power $R^2$ drops `0.3374 -> -0.0894` as stale within-run history ages; `g=25` vibration `nRMSE` dips slightly only because shorter high-variance runs (`dataset17/18`) have `< 26` windows and exit the `g=25` slice.)*

---

## 5. Negative Findings & Runtime Guarantees

1. **Cross-modal regression rejected:** Both `ridge_cross_modal` and `pls_cross_modal` scored negative pooled LORO $R^2$ across all 3 physical modalities and did not improve over within-run `running_mean_history`.
2. **Stacked blend rejected:** Run-cluster 95% CIs of `(best_baseline_nRMSE - stacked_nRMSE)` overlapped zero for vibration (`[-0.1500, 0.0072]`), acoustic (`[-0.0634, 0.0878]`), and power (`[-0.0831, 0.0032]`).
3. **Conformal coverage is marginal, not conditional per run:** Pooled coverage (`0.882–0.892`) sits slightly below `0.90`, and individual shifted runs (`dataset16–18`, `dataset27`) drop to `0.698–0.833`.
4. **Pure-NumPy Runtime & Recovery Reveal:** Exported to `backend/model_store/reconstruction_v2.npz` + `reconstruction_meta.json`, run via `backend/app/models/ghost/reconstruct_runtime.py` (`no torch/sklearn`), emitting `observed=false, inferred=true` and `reconstruction_reveal` events comparing inferred vs newly observed features on recovery.

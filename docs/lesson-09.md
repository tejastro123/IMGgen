# IMAGEGEN-AI — Lesson 09

## DDIM Sampling and Generation Acceleration

**Phase:** Diffusion sampling and model evaluation  
**Project:** IMAGEGEN-D1  
**Model:** Lesson 07 epsilon-prediction `DiffusionUNet`  
**Dataset target:** CIFAR-10, 32 × 32 RGB  
**Lesson type:** Mathematics, algorithm engineering, controlled inference experiments

> **Execution status:** The code and files in this lesson were authored but were not executed or tested. Follow the run instructions in `README.md` when you are ready.

---

## 1. Lesson overview

The original DDPM sampler performs one neural-network evaluation at every training timestep. With 1,000 training timesteps, generating one image requires approximately 1,000 sequential U-Net evaluations. DDIM constructs a family of non-Markovian sampling processes that preserve the DDPM training objective while allowing a shorter reverse trajectory.

The central engineering change is at inference time: use the same trained epsilon-prediction network, but evaluate it at a selected subsequence of training timesteps.

### Learning objectives

By the end of this lesson, you should be able to:

1. Explain how DDIM differs from ancestral DDPM sampling.
2. Derive the predicted-clean-image estimate.
3. Derive and implement the generalized DDIM variance.
4. Explain the role of the stochasticity parameter \(\eta\).
5. Select a reduced inference timestep sequence from the training schedule.
6. Generate images with 10–250 denoising evaluations using a model trained with 1,000 diffusion timesteps.
7. Design controlled speed comparisons between DDPM and DDIM.

### Prerequisites

- Lessons 02–03: forward diffusion and epsilon prediction.
- Lesson 06: the timestep-conditioned `DiffusionUNet`.
- Lesson 07: checkpoint format, `DDPMSchedule`, and ancestral DDPM sampler.
- Lesson 08: deterministic seeds and evaluation discipline.

---

## 2. Notation and indexing convention

The Lesson 07 implementation stores `T` schedule entries using zero-based tensor indices:

| Mathematical notation | Lesson 07 code index | Meaning |
|---|---:|---|
| \(x_0\) | — | Clean image |
| \(x_1\) | `0` | Image after first noising transition |
| \(x_t\) | `t - 1` | Noisy image at paper timestep \(t\) |
| \(x_T\) | `T - 1` | Most heavily noised training state |
| Clean destination | `-1` | Special sentinel with \(\bar\alpha=1\) |

The schedule stores:

\[
\alpha_t = 1-\beta_t,\qquad
\bar\alpha_t=\prod_{s=1}^{t}\alpha_s.
\]

In code, the corresponding cumulative-alpha value for an in-range index is `schedule.alpha_bars[index]`.

The final reverse transition goes from the lowest selected training index to the clean image. This destination is represented with `previous_index = -1` and \(\bar\alpha_{-1}=1\). This sentinel is not a training timestep passed to the U-Net.

---

## 3. Why DDIM sampling can be faster

### 3.1 Ancestral DDPM sampling

A DDPM reverse chain approximates the reverse of a Markov diffusion process:

\[
p_\theta(x_{t-1}\mid x_t)
=\mathcal N\bigl(\mu_\theta(x_t,t),\Sigma_\theta(x_t,t)\bigr).
\]

A conventional ancestral sampler visits every training timestep in descending order. The sequential dependency prevents evaluating all denoising steps in parallel.

### 3.2 DDIM viewpoint

DDIM defines a family of non-Markovian forward processes whose one-time marginals remain compatible with the DDPM denoising objective. The resulting reverse process can follow a subsequence of training timesteps. The network is not retrained for the shorter trajectory.

The paper reports substantial sampling speedups in its experimental setting. Those historical results are not a performance guarantee for IMAGEGEN-D1; our own timings must be measured on the target GPU and checkpoint.

---

## 4. Deriving the DDIM update

### 4.1 Start from the forward marginal

The DDPM forward marginal is:

\[
q(x_t\mid x_0)=
\mathcal N\left(
\sqrt{\bar\alpha_t}x_0,
(1-\bar\alpha_t)I
\right).
\]

Equivalently, a noisy sample can be written as:

\[
x_t=\sqrt{\bar\alpha_t}x_0+
\sqrt{1-\bar\alpha_t}\,\epsilon,
\qquad \epsilon\sim\mathcal N(0,I).
\]

The learned model predicts the noise:

\[
\epsilon_\theta(x_t,t)\approx\epsilon.
\]

### 4.2 Estimate the clean image

Rearrange the forward marginal and replace the unknown noise with the model prediction:

\[
\boxed{
\hat x_0(x_t,t)=
\frac{x_t-\sqrt{1-\bar\alpha_t}\,
\epsilon_\theta(x_t,t)}
{\sqrt{\bar\alpha_t}}
}
\]

This is the predicted clean image for the current noisy state. The implementation optionally clips it to the data range \([-1,1]\), matching the normalization used for CIFAR-10 in Lesson 07.

### 4.3 Choose a previous inference timestep

Let the selected inference trajectory be:

\[
\tau_1<\tau_2<\cdots<\tau_S,
\]

where \(S\ll T\) for accelerated sampling. During reverse generation, the sampler moves from \(\tau_i\) to \(\tau_{i-1}\). The final move uses the clean sentinel with \(\bar\alpha_{\tau_0}=1\).

For a current index \(t\) and its previous selected index \(s<t\), define:

\[
\sigma_t(\eta)=
\eta\sqrt{
\frac{1-\bar\alpha_s}{1-\bar\alpha_t}}
\sqrt{1-\frac{\bar\alpha_t}{\bar\alpha_s}}.
\]

The implementation uses \(\eta\in[0,1]\). This range keeps the stochastic variance within the conventional interpolation used in the lesson experiments.

### 4.4 DDIM update equation

The generalized reverse update is:

\[
\boxed{
\begin{aligned}
x_s={}&\sqrt{\bar\alpha_s}\,\hat x_0
+\sqrt{1-\bar\alpha_s-\sigma_t^2}\,
\epsilon_\theta(x_t,t)\\
&+\sigma_t z,
\qquad z\sim\mathcal N(0,I).
\end{aligned}
}
\]

The three terms have distinct roles:

1. **Predicted-signal term:** carries the estimated clean image to the previous noise level.
2. **Noise-direction term:** preserves the component of the current state explained by predicted noise.
3. **Stochastic term:** injects additional Gaussian noise when \(\eta>0\).

The clean terminal transition has \(\bar\alpha_s=1\), so both the direction and stochastic terms vanish.

---

## 5. Understanding eta

### 5.1 Deterministic DDIM: \(\eta=0\)

When:

\[
\eta=0\quad\Longrightarrow\quad\sigma_t=0,
\]

the sampler adds no new random noise after the initial latent \(x_T\) is drawn. Given the same model, schedule, initial latent, timestep path, and clipping policy, the resulting trajectory is deterministic.

This is the default setting for controlled comparisons.

### 5.2 Stochastic DDIM: \(0<\eta\leq1\)

Positive values inject additional noise at each nonterminal reverse step. This changes the sampling trajectory and can change sample diversity and fidelity. It does not change the learned model weights.

For adjacent training timesteps, \(\eta=1\) gives the DDPM posterior variance coefficient. For a skipped trajectory, it gives the corresponding generalized DDIM variance.

### 5.3 Experimental eta values

The included eta sweep script supports:

- `0.0`: deterministic trajectory.
- `0.5`: intermediate stochasticity.
- `1.0`: maximum stochasticity in the supported range.

Do not assume that the best eta is universal. Compare repeated sample grids and quantitative metrics using the same checkpoint and step budget.

---

## 6. Reducing the inference-step count

The training process used \(T=1000\) schedule entries. The DDIM sampler selects \(S\) indices from this set.

The provided `make_inference_timesteps` function creates a uniformly spaced ascending sequence including both endpoints. The sampler traverses it in reverse.

Example for a 10-step inference path:

\[
\tau=[0,111,222,333,444,555,666,777,888,999]
\]

The actual indices are produced by rounding a `linspace` sequence. The exact values are saved in the code's timestep-selection routine.

| Inference evaluations | Relative U-Net evaluation count vs 1,000-step DDPM |
|---:|---:|
| 10 | 1% |
| 20 | 2% |
| 50 | 5% |
| 100 | 10% |
| 250 | 25% |
| 500 | 50% |
| 1,000 | 100% |

These are ratios of model evaluations, not guaranteed wall-clock speedups. Fixed overhead, memory movement, batch size, and GPU utilization affect actual runtime.

---

## 7. Code package guide

### 7.1 Core sampler

`src/imagegen_ddim/sampler.py`

Contains:

- `make_inference_timesteps(...)`: selects training indices for a reduced trajectory.
- `sample_ddim(...)`: performs DDIM denoising using the Lesson 07 epsilon-prediction model and schedule.

The function accepts an optional `initial_noise` tensor. This makes it possible to provide exactly the same initial latent to two sampling runs when designing controlled comparisons.

### 7.2 Checkpoint loading

`scripts/_common.py`

Loads the Lesson 07 checkpoint, reconstructs `DiffusionUNet` using the saved model configuration, selects either online or EMA parameters, and rebuilds the exact diffusion schedule saved in the checkpoint configuration.

Only load trusted local checkpoint files. The Lesson 07 checkpoint contains more than model weights, so the loader uses `weights_only=False` to preserve compatibility with its payload format.

### 7.3 Sampling scripts

| File | Purpose |
|---|---|
| `scripts/sample_ddim.py` | Generate a grid at a chosen step count and eta |
| `scripts/benchmark_samplers.py` | Compare full DDPM and multiple DDIM budgets |
| `scripts/eta_sweep.py` | Compare stochasticity settings |

### 7.4 Configuration

`configs/ddim_cifar10.yaml` contains the inference experiment defaults. The exact beta schedule is reconstructed from the checkpoint's saved training configuration, not from an independently guessed schedule.

---

## 8. Installation and execution instructions

Follow `README.md` for full PowerShell commands. The essential sequence is:

1. Extract the Lesson 09 ZIP.
2. Keep the Lesson 07 project folder intact.
3. Install the listed dependencies into the environment used by Lesson 07.
4. Point `--project-root` to Lesson 07 and `--checkpoint` to the desired checkpoint.
5. Generate fixed-seed DDIM grids at 10, 20, 50, 100, and 250 steps.
6. Compare those grids with a full DDPM grid from the same checkpoint.
7. Run the eta sweep at a fixed timestep budget.
8. Retain all output files and benchmark CSVs in the research log.

### Recommended first command

```powershell
python scripts/sample_ddim.py `
  --project-root "C:\AI\IMAGEGEN-AI-Lesson-07" `
  --checkpoint "C:\AI\IMAGEGEN-AI-Lesson-07\outputs\cifar10_ddpm_100k\checkpoint_last.pt" `
  --weights ema `
  --steps 50 `
  --eta 0.0 `
  --num-images 16 `
  --batch-size 1 `
  --seed 1234 `
  --device cuda `
  --output outputs\ddim_50_eta0.png
```

Use the actual checkpoint path from your machine. If the 100K run has not completed, point to the latest valid checkpoint you have.

---

## 9. Controlled benchmark protocol

To compare speed fairly:

1. Use one fixed checkpoint.
2. Choose online or EMA weights and keep that choice fixed.
3. Use the same initial RNG seed for each method.
4. Keep batch size and image count fixed.
5. Close other GPU-heavy applications.
6. Synchronize CUDA before and after timed regions.
7. Repeat the benchmark when possible; report median and dispersion rather than relying on one timing.
8. Save generated grids alongside timing records.

### Important comparison nuance

The same seed makes the initial noise reproducible for each method. DDPM and stochastic DDIM may consume additional random numbers during their trajectories, so their later stochastic states are not expected to match exactly. With \(\eta=0\), DDIM adds no per-step random noise.

Do not interpret a faster run as a better model. Compare runtime and generated-image quality separately.

---

## 10. Research experiment matrix

| Experiment | Sampler | Steps | Eta | Fixed factors |
|---|---|---:|---:|---|
| A | DDPM | 1,000 | Native | Checkpoint, weights, seed, batch |
| B | DDIM | 10 | 0.0 | Same checkpoint and seed |
| C | DDIM | 20 | 0.0 | Same checkpoint and seed |
| D | DDIM | 50 | 0.0 | Same checkpoint and seed |
| E | DDIM | 100 | 0.0 | Same checkpoint and seed |
| F | DDIM | 250 | 0.0 | Same checkpoint and seed |
| G | DDIM | 50 | 0.5 | Same checkpoint and seed |
| H | DDIM | 50 | 1.0 | Same checkpoint and seed |

Record:

- checkpoint step and file hash;
- EMA or online weights;
- PyTorch and CUDA versions;
- GPU model and power mode;
- image count and batch size;
- inference step count and eta;
- wall-clock time and seconds per image;
- output-grid path;
- FID or other quality metric, when measured using a consistent protocol.

---

## 11. Limitations and failure modes

### 11.1 Too few inference steps

A very short trajectory can skip important denoising transitions. A 10-step output may be substantially worse than a 50- or 100-step output. This depends on the trained model and schedule.

### 11.2 Training and inference schedule mismatch

The sampler must use the same cumulative-alpha schedule as training. The included loader reconstructs it using the checkpoint configuration. Do not change the beta schedule when sampling a trained checkpoint.

### 11.3 Wrong prediction parameterization

This sampler expects epsilon prediction:

\[
\epsilon_\theta(x_t,t).
\]

It is not directly compatible with a model trained to predict \(x_0\) or velocity (`v`) without changing the conversion equations.

### 11.4 Clipping

Clipping \(\hat x_0\) to [-1, 1] is consistent with the normalized CIFAR-10 data range but changes the reverse trajectory. Keep clipping consistent during controlled comparisons.

### 11.5 GPU memory

Sampling is less memory-intensive than training because gradients are disabled, but attention activations and batch size still matter. Start with batch size 1 on the 6 GB RTX 4050.

---

## 12. Assignment

- [ ] Generate a 50-step deterministic DDIM grid.
- [ ] Generate 10-, 20-, 100-, and 250-step grids.
- [ ] Compare all grids with full 1,000-step DDPM.
- [ ] Run eta = 0, 0.5, and 1.0 at 50 steps.
- [ ] Benchmark seconds per image.
- [ ] Record hardware and checkpoint metadata.
- [ ] Explain the three terms in the DDIM update equation.
- [ ] Explain why DDIM can use a reduced inference path without retraining.

---

## 13. References

1. Song, J., Meng, C., & Ermon, S. (2020; ICLR 2021). **Denoising Diffusion Implicit Models.** arXiv:2010.02502. https://arxiv.org/abs/2010.02502
2. Ho, J., Jain, A., & Abbeel, P. (2020). **Denoising Diffusion Probabilistic Models.** arXiv:2006.11239. https://arxiv.org/abs/2006.11239
3. PyTorch documentation. **`torch.inference_mode`.** https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html

---

## 14. Next lesson

**Lesson 10 — Sampling Quality, Conditional Generation Foundations, and Image Interpolation**

The next stage will use the deterministic DDIM trajectory to study latent interpolation, reproducibility, and how model outputs change under controlled changes to the initial latent. It will also consolidate our first sampling-quality comparisons before introducing text conditioning.

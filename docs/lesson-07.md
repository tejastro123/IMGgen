# IMAGEGEN-AI — Lesson 07

## End-to-End DDPM Training Pipeline and First CIFAR-10 Training Run

| Field | Specification |
|---|---|
| Project | IMAGEGEN-AI / IMAGEGEN-D1 |
| Phase | 01 — Mathematical and architectural foundations |
| Lesson | 07 |
| Track | Research implementation |
| Primary framework | PyTorch |
| Model | Custom timestep-conditioned diffusion U-Net |
| Dataset | CIFAR-10, unconditional, RGB 32 × 32 |
| Prediction target | Gaussian noise (epsilon) |
| Training objective | Simplified DDPM epsilon-prediction MSE |
| Hardware target | NVIDIA RTX 4050 Laptop GPU, 6 GB VRAM |
| Deliverable | Reproducible training, EMA, checkpointing, and ancestral sampling pipeline |

---

## 1. Lesson overview

Lessons 01–06 established the generative modelling problem, DDPM mathematics, the epsilon-prediction objective, timestep embeddings, convolutional building blocks, and a complete U-Net. This lesson joins those pieces into a reproducible experiment.

The aim is not to produce impressive samples in a handful of steps. The aim is to create a correct, observable, resumable training system that can be run for longer experiments on CIFAR-10 and compared scientifically.

### Learning objectives

By the end of this lesson, you should be able to:

1. Explain every operation in one DDPM optimizer update.
2. Load and normalize CIFAR-10 images for the model's `[-1, 1]` input domain.
3. Sample a diffusion timestep and Gaussian noise for each training image.
4. Build the noised image using the closed-form forward process.
5. Train the U-Net to predict the sampled noise.
6. Use gradient accumulation, gradient clipping, and CUDA automatic mixed precision (AMP).
7. Maintain an exponential moving average (EMA) copy of the model.
8. Save and resume model, optimizer, scheduler, scaler, and random-number-generator state.
9. Generate images using the reverse ancestral DDPM process.
10. Record experiment settings and interpret training evidence without overstating sample quality.

### Prerequisites

- Lessons 01–06, particularly the forward diffusion identity and epsilon objective.
- Python 3.11 and basic command-line usage.
- PyTorch tensors, autograd, modules, and optimizers.
- A working PyTorch installation; CUDA is required for GPU acceleration but not for the CPU smoke test.

---

## 2. System architecture

![DDPM training lifecycle](outputs/training_pipeline.png)

The training system has six principal stages:

1. **Data:** decode CIFAR-10 RGB images and normalize them from `[0, 1]` to `[-1, 1]`.
2. **Noise sampling:** draw an independent integer timestep and Gaussian noise tensor for each image.
3. **Forward process:** construct the noisy tensor in one operation using the closed-form DDPM marginal.
4. **Denoiser:** call the custom U-Net with `(x_t, t)` and predict the noise.
5. **Optimization:** minimize epsilon-prediction MSE, accumulate gradients, unscale and clip gradients, then update AdamW.
6. **Stabilization and persistence:** update EMA weights and periodically save a complete checkpoint.

Sampling is a separate inference operation. It starts from standard Gaussian noise and repeatedly applies the learned reverse transition, using the EMA model when available.

### Repository map

```text
IMAGEGEN-AI-Lesson-07/
├── lesson-07.md
├── README.md
├── requirements.txt
├── configs/
│   └── ddpm_cifar10.yaml
├── src/imagegen/
│   ├── models/                  # Lesson 06 U-Net and blocks
│   ├── diffusion/
│   │   ├── schedule.py
│   │   └── sampler.py
│   └── training/
│       ├── objective.py
│       ├── ema.py
│       └── checkpoint.py
├── scripts/
│   ├── train_cifar10.py
│   ├── sample_cifar10.py
│   └── smoke_train.py
├── experiments/
│   ├── profile_model.py
│   └── plot_schedule.py
├── tests/
│   ├── conftest.py
│   └── test_training_components.py
├── docs/
│   └── experiment_log_template.md
└── outputs/
    ├── training_pipeline.png
    ├── diffusion_schedule.png
    └── model_profile.csv
```

---

## 3. Mathematical foundation of the training step

### 3.1 Data distribution and normalization

A CIFAR-10 image is represented in PyTorch as a tensor

\[
 x_0 \in \mathbb{R}^{B\times 3\times 32\times 32}.
\]

`ToTensor()` maps integer image channels to `[0, 1]`. We then normalize each channel using mean and standard deviation equal to `0.5`:

\[
 x_{\mathrm{norm}} = \frac{x_{[0,1]} - 0.5}{0.5}
 = 2x_{[0,1]} - 1.
\]

The network therefore receives values in `[-1, 1]`. The reverse sampler clips denoised samples to this same range before saving them as images.

### 3.2 Zero-based timestep convention

The schedule stores `T` transitions with array indices `0, ..., T-1`. Array index `i` corresponds to paper timestep `i+1`, because paper notation reserves `x_0` for the clean image. Thus the first noising transition uses code index `0`; it does not mean that the clean image is already noisy.

### 3.3 Sampling the training variables

For every image in a minibatch, sample

\[
 t_i \sim \operatorname{Uniform}\{0,\ldots,T-1\},
 \qquad \epsilon_i \sim \mathcal{N}(0,I).
\]

The timestep is sampled independently per image, not once for the entire batch. This gives the denoiser training examples spanning the full noise range within and across minibatches.

### 3.4 Closed-form forward diffusion

Define

\[
 \alpha_t = 1-\beta_t,
 \qquad
 \bar\alpha_t = \prod_{s=0}^{t}\alpha_s.
\]

Then the noised training input is

\[
 x_t = \sqrt{\bar\alpha_t}\,x_0
 + \sqrt{1-\bar\alpha_t}\,\epsilon.
\]

No loop over earlier timesteps is required to construct `x_t`. The schedule gathers `\bar\alpha_t` for each batch member and broadcasts it over channel and spatial dimensions.

### 3.5 Epsilon-prediction objective

The model is conditional on both the noised image and timestep:

\[
 \hat\epsilon = \epsilon_\theta(x_t,t).
\]

The simplified DDPM loss is

\[
 \mathcal{L}_{\mathrm{simple}}(\theta) =
 \mathbb{E}_{x_0,t,\epsilon}
 \left[\left\|\epsilon-\epsilon_\theta(x_t,t)\right\|_2^2\right].
\]

In the implementation, `torch.nn.functional.mse_loss` averages over the batch, channels, and pixels. The prediction and target are explicitly converted to float32 for the reduction, even when the convolutional forward pass uses autocast. This is a practical numerical-stability choice.

### 3.6 One optimizer update with gradient accumulation

Let `K` be the number of micro-batches accumulated per optimizer update. The code backpropagates

\[
 \frac{1}{K}\mathcal{L}_k
\]

for each micro-batch `k`, so the accumulated gradient approximates the gradient of the mean loss across the effective batch. For example:

\[
 B_{\mathrm{micro}}=4,\quad K=4
 \quad\Rightarrow\quad
 B_{\mathrm{effective}}\approx 16.
\]

This is an effective-batch equivalence for gradient averaging; it does not make the runtime or activation memory identical to a single batch of 16.

After accumulation:

1. Unscale AMP gradients, if AMP is enabled.
2. Clip the global gradient norm.
3. Execute the optimizer update.
4. Update the learning-rate scheduler.
5. Update the EMA model.

### 3.7 Automatic mixed precision

AMP lets eligible operations, including many convolutions, use lower-precision arithmetic while other operations remain in float32. With float16 AMP, gradient scaling reduces the risk that small gradients underflow during backpropagation.

The implementation uses the current `torch.autocast` and `torch.amp.GradScaler` APIs. It enables CUDA float16 AMP only when CUDA is available and the configuration requests it. On CPU, AMP is disabled automatically.

### 3.8 Exponential moving average

The EMA parameters are updated after a successful optimizer step:

\[
 \theta_{\mathrm{EMA}} \leftarrow
 \gamma\theta_{\mathrm{EMA}} + (1-\gamma)\theta.
\]

Here `gamma` is close to one (default `0.9999`). EMA smooths parameter changes across optimizer updates and is commonly used as the sampling model in diffusion experiments. EMA is not a second optimizer and receives no gradients.

### 3.9 Checkpoint state

A resumable checkpoint stores:

- online model parameters;
- EMA parameters and EMA decay;
- optimizer state (including AdamW moments);
- learning-rate scheduler state;
- AMP scaler state;
- optimizer step and epoch counters;
- resolved configuration;
- Python, NumPy, CPU PyTorch, and available CUDA RNG state.

Exact mid-epoch replay is not promised: the DataLoader sampler's internal cursor is not serialized. A resumed run restores the main RNG streams and begins a new loader iterator. Record this when strict reproducibility matters.

---

## 4. Reverse ancestral DDPM sampling

After training, generation starts from

\[
 x_T \sim \mathcal{N}(0,I).
\]

At a code timestep `t`, first recover an estimate of the clean image:

\[
 \hat{x}_0 = \frac{x_t -
 \sqrt{1-\bar\alpha_t}\,\epsilon_\theta(x_t,t)}
 {\sqrt{\bar\alpha_t}}.
\]

The implementation clips `\hat{x}_0` to `[-1,1]` by default. The true DDPM posterior conditioned on `x_0` has mean

\[
 \tilde\mu_t(x_t,\hat{x}_0) =
 \tilde c_{1,t}\hat{x}_0 + \tilde c_{2,t}x_t,
\]

where

\[
 \tilde c_{1,t} =
 \frac{\beta_t\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_t},
 \qquad
 \tilde c_{2,t} =
 \frac{(1-\bar\alpha_{t-1})\sqrt{\alpha_t}}
 {1-\bar\alpha_t},
\]

and

\[
 \tilde\beta_t =
 \beta_t\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}.
\]

Sample

\[
 x_{t-1} = \tilde\mu_t + \sqrt{\tilde\beta_t}z,
 \qquad z\sim\mathcal{N}(0,I),
\]

for nonterminal transitions. At the final reverse transition (code index `0`), no random posterior noise is added because the posterior variance is exactly zero.

The supplied sampler implements the full ancestral chain. It is intentionally not a DDIM or reduced-step sampler; those are separate methods to study later.

---

## 5. Research configuration

The default configuration is deliberately moderate for a 6 GB laptop GPU. It is a starting point, not a guarantee that every background workload or driver setup will fit.

| Parameter | Default | Role |
|---|---:|---|
| Image size | 32 × 32 | CIFAR-10 resolution |
| U-Net widths | 32, 64, 128 | Feature channels by scale |
| Residual blocks | 2 per level | Feature transformation |
| Attention levels | 16 × 16, 8 × 8 | Spatial attention |
| Diffusion transitions | 1,000 | Forward/reverse process length |
| Beta schedule | Linear, 1e-4 → 0.02 | Noise variance |
| Prediction target | Epsilon | Gaussian noise |
| Micro-batch | 4 | Images per forward pass |
| Accumulation | 4 | Effective batch ≈ 16 |
| Optimizer | AdamW | Parameter updates |
| Learning rate | 2e-4 | Initial peak rate |
| Warmup | 500 steps | Stabilize early optimization |
| Minimum LR ratio | 0.1 | Cosine decay floor |
| Gradient clipping | 1.0 | Global norm bound |
| AMP | Enabled on CUDA | VRAM/throughput trade-off |
| EMA decay | 0.9999 | Smoothed inference weights |
| Optimizer steps | 100,000 | Long-run target; adjust after profiling |

The Lesson 06 default U-Net has **3,484,803 trainable parameters**. Its fp32 parameter tensor storage alone is approximately **13.29 MiB**; this is not the full training-memory requirement. Activations, gradients, optimizer state, temporary attention tensors, CUDA context, and data buffers also consume memory.

### RTX 4050 starting strategy

1. First run `smoke_train.py` and `pytest`.
2. Begin with the default micro-batch of 4 and AMP enabled.
3. If CUDA out-of-memory occurs, lower micro-batch to 2 before changing the architecture.
4. Increase gradient accumulation to preserve the approximate effective batch if desired.
5. If still constrained, use a smaller `base_channels` (e.g. 16) and record the architecture change as a separate experiment.
6. Do not compare runs with different model width or effective batch as though only one training variable changed.

---

## 6. Environment setup

From the extracted lesson directory, create and activate the virtual environment on Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install PyTorch using the official selector for the CUDA build compatible with your driver, then install the lesson requirements:

```powershell
pip install -r requirements.txt
```

Verify the runtime:

```powershell
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU mode')"
```

Official PyTorch installation selector: <https://pytorch.org/get-started/locally/>.

---

## 7. Execution guide

### Step 1 — Run the CPU/GPU smoke test

```powershell
python scripts/smoke_train.py
```

This uses random synthetic tensors and a smaller U-Net. It verifies a forward diffusion sample, epsilon loss, backward pass, gradient clipping, optimizer update, EMA update, and output tensor contract. It does **not** train on CIFAR-10 or demonstrate image quality.

### Step 2 — Run automated tests

```powershell
pytest -q
```

The test suite checks schedule identities, posterior boundaries, loss gradients, EMA updates, sampler shape/range/mode restoration, and checkpoint round-tripping.

### Step 3 — Profile the selected U-Net

```powershell
python experiments/profile_model.py
python experiments/plot_schedule.py
```

Results are written to `outputs/model_profile.csv` and `outputs/diffusion_schedule.png`.

### Step 4 — Start with a short training run

```powershell
python scripts/train_cifar10.py --max-steps 100 --batch-size 2 --output-dir outputs/smoke_cifar10
```

The first run downloads CIFAR-10 into `data/`. This command is an integration check only; 100 optimizer steps are not sufficient to expect meaningful generated images.

### Step 5 — Run a longer experiment

```powershell
python scripts/train_cifar10.py
```

The default training target is defined in `configs/ddpm_cifar10.yaml`. Logs and checkpoints are stored under `outputs/cifar10_ddpm/`.

### Step 6 — Resume from the latest checkpoint

```powershell
python scripts/train_cifar10.py --resume outputs/cifar10_ddpm/checkpoint_last.pt
```

Keep the model architecture, diffusion schedule, batch/accumulation settings, learning rate, EMA decay, and total-step target consistent with the checkpoint. The trainer rejects changes to these critical experiment settings; create a new output directory for a deliberate new experiment.

### Step 7 — Generate an image grid

```powershell
python scripts/sample_cifar10.py --checkpoint outputs/cifar10_ddpm/checkpoint_last.pt --num-images 16 --batch-size 4
```

The sampler prefers EMA weights and writes an image grid to `outputs/samples/ema_samples.png`. It runs all configured reverse diffusion transitions, which can take time. For an untrained or very short-trained checkpoint, noise-like or incoherent output is expected.

---

## 8. Outputs and diagnostics

A completed training run should produce:

```text
outputs/cifar10_ddpm/
├── config_used.yaml
├── training_log.csv
└── checkpoint_last.pt

outputs/samples/
└── ema_samples.png
```

### Interpreting the loss

- The epsilon MSE is stochastic because new images, timesteps, and noise are sampled every micro-batch.
- A single loss value does not establish convergence.
- Inspect a moving average over many optimizer steps.
- Watch for NaN/Inf values, repeated AMP overflow skips, exploding gradient norms, and unexpected learning-rate behavior.
- A declining training loss is useful but does not by itself prove sample quality or diversity.

### First quality checks

1. Generate several fixed-seed grids at recorded checkpoints.
2. Inspect whether samples become less noise-like over training.
3. Compare EMA and online weights under the same sampling seed.
4. Check for mode collapse or repeated visual patterns.
5. Keep the checkpoint, config, loss log, seed, and sample grid together.

Do not report an FID score from a tiny or invalid sample set. A defensible FID evaluation requires a declared preprocessing pipeline, a sufficiently large generated sample set, compatible reference statistics, and a named implementation. Precision/recall or other distributional metrics can complement visual inspection, but each metric has assumptions and limitations.

---

## 9. Research experiments

Run one controlled change at a time.

| Experiment | Baseline | Change | Evidence to record |
|---|---|---|---|
| EXP-07-A | micro-batch 4, accumulation 4 | micro-batch 2, accumulation 8 | peak VRAM, throughput, effective batch |
| EXP-07-B | AMP on | AMP off | peak VRAM, step time, loss stability |
| EXP-07-C | EMA 0.9999 | EMA 0.999 | fixed-seed sample grids, weight difference |
| EXP-07-D | base width 32 | base width 16 | parameters, peak VRAM, throughput, sample quality |
| EXP-07-E | 1,000 DDPM steps | future sampler study | sampling calls, latency, sample fidelity |

For fair comparisons, hold the dataset split, normalization, random seed policy, optimizer, effective batch size, training-step budget, and evaluation procedure constant unless that variable is the subject of the experiment.

### Assignments

- [ ] Run the smoke test and automated tests.
- [ ] Execute a 100-step CIFAR-10 integration run.
- [ ] Inspect `training_log.csv` for finite loss and gradient norms.
- [ ] Save a checkpoint and successfully resume it.
- [ ] Generate a fixed-seed sample grid.
- [ ] Profile the default architecture and compare it with base width 16.
- [ ] Fill in the experiment log for one controlled comparison.
- [ ] Explain why 100 training steps cannot establish model quality.

### Research questions

1. Why does per-image timestep sampling expose the denoiser to different noise levels in one batch?
2. Why must the target noise be the exact noise tensor used to construct `x_t`?
3. What is the difference between micro-batch size and effective batch size?
4. Why are gradients unscaled before gradient clipping?
5. Why can AMP overflow cause an optimizer update to be skipped?
6. What type of variation does EMA suppress, and what responsiveness does it trade away?
7. Which parts of a checkpoint are required to resume optimization rather than merely run inference?
8. Why is the first reverse transition handled without adding posterior noise?
9. Why can training loss fall while sample quality remains poor?
10. How would you design an ablation to isolate the effect of attention placement?

---

## 10. Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| CUDA out of memory | Micro-batch or attention activation too large | Reduce `--batch-size`; keep accumulation consistent |
| CUDA requested but unavailable | CPU-only PyTorch build or driver/runtime mismatch | Reinstall a compatible CUDA build from the official selector |
| Slow CPU training | Full U-Net and long diffusion training are compute-heavy | Use CPU only for smoke tests; run real training on CUDA |
| Loss is NaN/Inf | Overflow, invalid config, or unstable arithmetic | Disable AMP, inspect inputs, lower LR, inspect gradients |
| Repeated AMP skips | Float16 overflow | Try smaller LR or temporarily disable AMP and compare |
| Checkpoint architecture mismatch | Changed model config | Restore the checkpoint's original architecture config |
| Sampling appears random | Model is untrained or undertrained | Train longer; do not expect quality from smoke runs |
| Images have incorrect brightness | Normalization mismatch | Keep training and sample conversion consistent with `[-1,1]` |

---

## 11. References

1. Ho, J., Jain, A., & Abbeel, P. (2020). **Denoising Diffusion Probabilistic Models.** NeurIPS 2020. <https://arxiv.org/abs/2006.11239>
2. Nichol, A. Q., & Dhariwal, P. (2021). **Improved Denoising Diffusion Probabilistic Models.** ICML 2021. <https://arxiv.org/abs/2102.09672>
3. PyTorch. **Automatic Mixed Precision package (`torch.amp`).** <https://docs.pytorch.org/docs/stable/amp.html>
4. PyTorch. **Automatic Mixed Precision examples.** <https://docs.pytorch.org/docs/stable/notes/amp_examples.html>
5. PyTorch. **Saving and Loading Models.** <https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html>

---

## 12. Exit criteria and next lesson

Lesson 07 is complete when the student can run a CIFAR-10 training step, save and resume a checkpoint, and run the ancestral sampler from the EMA weights. A short smoke run validates software integration only; it is not a successful generative-model result.

**Lesson 08 — Sampling, Evaluation, and Training Diagnostics** will focus on reverse-process correctness, fixed-noise comparisons, EMA versus online samples, loss visualization, sample grids, FID methodology, and experiment reproducibility. We will then use those tools to evaluate longer IMAGEGEN-D1 runs.

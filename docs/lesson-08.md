# IMAGEGEN-AI — Lesson 08

## Sampling, Evaluation, and Training Diagnostics

**Phase:** Model training and evaluation  
**Project:** IMAGEGEN-D1 — unconditional CIFAR-10 DDPM  
**Level:** Advanced undergraduate / early research engineering  
**Framework:** PyTorch  
**Target hardware:** Windows + Python 3.11 + NVIDIA RTX 4050 Laptop GPU (6 GB VRAM)

---

## 0. Lesson purpose

Lesson 07 connected the custom U-Net to the CIFAR-10 training pipeline. Lesson 08 establishes how to decide whether the trained model is actually learning a useful image distribution.

This lesson adds four evaluation layers:

1. **Reproducible sampling:** compare online and EMA weights with matched random seeds.
2. **Optimization diagnostics:** inspect loss, gradient norm, and learning-rate history.
3. **Distribution-level evaluation:** compute Fréchet Inception Distance (FID) using a documented implementation and protocol.
4. **Quality and coverage evaluation:** estimate feature-space precision and recall using k-nearest-neighbour manifolds.

A falling denoising MSE is necessary evidence that the optimization objective is being learned, but it is not proof that generated images are semantically meaningful. Evaluation therefore combines training diagnostics, fixed-seed visual inspection, and distribution-level metrics.

![IMAGEGEN-D1 evaluation pipeline](outputs/evaluation_pipeline.png)

![FID and precision/recall feature-space concepts](outputs/metric_concepts.png)

### Deliverables

- `sample_grid.py`: deterministic online-versus-EMA grid generation.
- `evaluate_training_log.py`: loss, gradient-norm, and learning-rate diagnostics.
- `evaluate_fid.py`: FID via TorchMetrics.
- `evaluate_precision_recall.py`: feature-space k-NN precision and recall.
- `tools/metrics.py`: tested k-NN manifold metric implementation.
- Automated tests, configuration, reports, and this Markdown document.

> **Compatibility:** the evaluation scripts load `DiffusionUNet`, `DDPMSchedule`, and `sample_ddpm` from the Lesson 07 project. They do not alter the checkpoint or retrain the model.

---

## 1. Learning objectives

By the end of this lesson, you should be able to:

1. Explain why training loss and sample quality are different questions.
2. Produce reproducible image grids from a fixed checkpoint.
3. Compare online and EMA weights without changing the random-noise sequence.
4. Read loss, gradient norm, and learning-rate curves together.
5. Derive and interpret the Fréchet Inception Distance.
6. Explain the difference between generative precision and recall.
7. Identify common metric-protocol errors and finite-sample limitations.
8. Produce a reproducible evaluation report with checkpoint, seed, sample count, feature extractor, and preprocessing recorded.

## 2. Prerequisites

- Complete Lessons 01–07.
- A Lesson 07 project with the model source files under `src/imagegen/`.
- A checkpoint containing `model`, `ema`, and `config` entries.
- Python environment used for Lesson 07.
- CIFAR-10 test split (downloaded automatically by the scripts).
- CUDA is recommended for sampling, but training-log diagnostics and unit tests can run on CPU.

### Expected checkpoint structure

The current Lesson 07 checkpoint writer saves fields in this general structure:

```text
checkpoint_last.pt
├── model                 # online model state_dict
├── ema
│   ├── decay
│   └── model             # EMA model state_dict
├── optimizer
├── scaler
├── scheduler
├── optimizer_step
├── epoch
├── config
└── rng_state
```

The `config` value must contain `model` and `diffusion` sections. The evaluation loader checks these fields before sampling.

---

## 3. Reproducible sampling

### 3.1 Why fixed-seed sampling matters

A diffusion sampler begins with random Gaussian noise and injects additional noise during ancestral reverse steps. If the random-number sequence changes between two evaluations, visual differences can be caused by different starting noise rather than model weights.

For an online-versus-EMA comparison, hold these variables fixed:

- checkpoint file;
- random seed;
- number and ordering of generated samples;
- batch size;
- reverse sampler implementation;
- clipping behavior;
- device and numerical precision where possible.

The Lesson 08 sampling script creates a fresh `torch.Generator` with the same seed for each selected weight source. `--weights both` therefore generates an online grid and an EMA grid under matched random-number streams on the same device/software environment.

Exact bitwise reproducibility across different GPU models, library versions, or nondeterministic kernels is not guaranteed. Record the environment when conducting formal experiments.

### 3.2 Online and EMA parameter sets

Online parameters are updated directly by the optimizer:

\[
\theta_{n+1}=\theta_n-\eta\,\widehat{g}_n.
\]

EMA parameters follow an exponential moving average:

\[
\theta^{\text{EMA}}_n=
\lambda\theta^{\text{EMA}}_{n-1}+(1-\lambda)\theta_n.
\]

The EMA model can smooth noisy parameter updates, but a high decay coefficient also creates a long memory of earlier values. The effective weight of an initial value after \(n\) updates is proportional to \(\lambda^n\), assuming the same fixed decay at every update.

For \(\lambda=0.9999\) and \(n=1000\):

\[
0.9999^{1000}\approx0.9048.
\]

This illustrates why an EMA copy can lag far behind an online model during a short run. It does **not** prove that EMA is the cause of a poor sample grid; test both weight sets from the same checkpoint and seed.

### 3.3 Run the comparison

```powershell
python scripts/sample_grid.py `
  --project-root "C:\path\to\IMAGEGEN-AI-Lesson-07" `
  --checkpoint "C:\path\to\checkpoint_last.pt" `
  --weights both `
  --seed 1234 `
  --num-images 16 `
  --batch-size 4 `
  --device cuda
```

Expected output files resemble:

```text
outputs/lesson08_samples/
├── online_seed1234_step1000.png
├── ema_seed1234_step1000.png
└── comparison_seed1234.json
```

The checkpoint step in the filenames is read from the checkpoint; it is not assumed to be 1,000.

### 3.4 Visual inspection rubric

Assess more than whether a sample “looks good”. Record:

- **Global structure:** are there object-like spatial arrangements?
- **Local texture:** are patterns coherent rather than pixel-level noise?
- **Colour statistics:** do samples show a plausible range and spatial arrangement of colours?
- **Diversity:** are all generated images nearly identical?
- **Artifacts:** checkerboards, repeated motifs, colour banding, or unstable edges?
- **Online/EMA difference:** does one weight set show more coherent structure or merely smoother texture?

Visual inspection is useful but subjective; it must be paired with quantitative analysis.

---

## 4. Training-curve diagnostics

### 4.1 Denoising loss

The epsilon-prediction objective is:

\[
L_{\text{simple}}=\mathbb{E}_{x_0,t,\epsilon}
\left[\|\epsilon-\epsilon_\theta(x_t,t)\|_2^2\right].
\]

A decreasing training loss indicates that the model is becoming better at predicting the sampled noise under the training distribution and noise schedule. It does not directly measure semantic image quality or coverage of the data distribution.

### 4.2 Gradient norm

The training script records a clipped-gradient norm. The norm provides information about optimization scale and stability:

\[
\|g\|_2=\sqrt{\sum_i g_i^2}.
\]

Interpretation must account for gradient clipping. If the logged value is returned by `clip_grad_norm_`, it commonly represents the total norm calculated before clipping, while the gradients used by the optimizer are clipped to the configured maximum. Read the exact logging point in the trainer before interpreting the series.

Warning signs include:

- NaN or infinite values;
- repeated zero gradients;
- abrupt persistent spikes;
- long plateaus that coincide with a stalled loss;
- AMP overflow causing many skipped optimizer updates.

### 4.3 Learning-rate schedule

The learning rate controls optimizer update magnitude. A loss curve should be interpreted alongside the learning-rate curve. A small late-stage loss change may simply coincide with a low learning rate; it is not automatically evidence of convergence.

### 4.4 Run the diagnostics script

```powershell
python scripts/evaluate_training_log.py `
  --log "C:\path\to\training_log.csv" `
  --output-dir outputs/lesson08_diagnostics `
  --window 100
```

Outputs:

- `training_diagnostics.png`
- `training_summary.json`

The script expects `optimizer_step` and `loss`. `grad_norm` and `learning_rate` are plotted when present. The rolling mean is a visual aid and does not replace the raw loss series.

### 4.5 Example: uploaded 1,000-step run

The diagnostic script was also run against the `training_log.csv` supplied with the preceding Lesson 07 discussion. It parsed 1,000 rows (steps 1–1,000), with a first-100-step mean loss of approximately `0.9370` and last-100-step mean loss of approximately `0.0680`. The generated chart and JSON summary are included under `outputs/uploaded_1000_step_log_analysis/`. These values describe that particular uploaded run only; rerun the script against the latest log after your longer training experiment.

---

## 5. Fréchet Inception Distance (FID)

### 5.1 Concept

FID compares feature distributions extracted from real and generated images. In the common Inception-v3 formulation, feature vectors are approximated by multivariate Gaussian distributions:

\[
\mathcal{N}(\mu_r,\Sigma_r),\qquad
\mathcal{N}(\mu_g,\Sigma_g).
\]

The Fréchet distance is:

\[
\operatorname{FID}=
\|\mu_r-\mu_g\|_2^2+
\operatorname{Tr}\left(
\Sigma_r+\Sigma_g-
2(\Sigma_r\Sigma_g)^{1/2}
\right).
\]

Lower FID generally indicates that the generated feature distribution is closer to the reference feature distribution under the chosen extractor and protocol. FID was introduced in the TTUR paper by Heusel et al. (2017).

### 5.2 What FID does not tell us

FID is not a complete measure of generative quality. It:

- depends on feature extractor architecture and weights;
- depends on preprocessing and image resizing;
- depends on sample count and finite-sample estimation;
- can hide different failure modes behind a single scalar;
- does not, by itself, tell us whether the model has good coverage or is producing a narrow subset of the data distribution.

### 5.3 FID protocol used here

Lesson 08 uses `torchmetrics.image.FrechetInceptionDistance` with the TorchMetrics / torch-fidelity Inception implementation. Real images come from the CIFAR-10 **test split**; generated images come from the selected online or EMA checkpoint weights.

The script supports feature dimensions 64, 192, 768, and 2048. These are different feature representations and their scores must not be mixed as though they were the same benchmark.

- `feature=64` is a lower-cost exploratory diagnostic.
- `feature=2048` is the conventional pool-3 dimensionality used in common FID reporting.
- For a 2048-dimensional covariance estimate, use more than 2048 examples; 5,000 or more is a more useful starting point where compute permits.
- A 256- or 1,000-sample result is a provisional trend indicator, not a definitive benchmark result.

The CIFAR-10 test split and this exact implementation constitute this project's internal protocol. Do not claim direct comparability with a published CIFAR-10 FID unless the reference paper's feature extractor, preprocessing, split, and sample count are reproduced.

### 5.4 Install optional dependencies

```powershell
pip install -r optional_eval_requirements.txt
```

The first metric run may download Inception feature weights. Internet access is required for that initial download unless the weights are already cached.

### 5.5 Exploratory FID run

```powershell
python scripts/evaluate_fid.py `
  --project-root "C:\path\to\IMAGEGEN-AI-Lesson-07" `
  --checkpoint "C:\path\to\checkpoint_last.pt" `
  --weights ema `
  --feature 64 `
  --num-samples 1000 `
  --batch-size 4 `
  --device cuda
```

### 5.6 Higher-dimensional FID run

```powershell
python scripts/evaluate_fid.py `
  --project-root "C:\path\to\IMAGEGEN-AI-Lesson-07" `
  --checkpoint "C:\path\to\checkpoint_last.pt" `
  --weights ema `
  --feature 2048 `
  --num-samples 5000 `
  --batch-size 4 `
  --device cuda `
  --output outputs/lesson08_diagnostics/fid_2048_5000.json
```

This is computationally expensive because ancestral DDPM sampling performs one denoiser evaluation per reverse timestep. Begin with a small exploratory run to verify the pipeline before launching a large evaluation.

---

## 6. Generative precision and recall

### 6.1 Why one metric is insufficient

Precision and recall describe complementary aspects of a generative model:

- **Precision:** how much of the generated distribution lies near the real-data manifold. It is associated with sample quality or fidelity.
- **Recall:** how much of the real-data manifold is covered by generated samples. It is associated with distribution coverage or diversity.

A model can have high precision and low recall if it generates a narrow set of convincing images. It can have higher recall but lower precision if generated samples cover more modes while including unrealistic outputs.

The improved precision/recall method of Kynkäänniemi et al. (2019) estimates non-parametric manifolds using k-nearest-neighbour radii in a feature space.

### 6.2 k-NN manifold estimate

For each real feature vector \(r_i\), let \(\rho_i\) be the distance to its \(k\)-th nearest *other* real feature vector. This defines a local ball around the real manifold point.

A generated feature \(g_j\) is covered by the real manifold if:

\[
\exists i:\quad \|g_j-r_i\|_2\leq\rho_i.
\]

Precision is the fraction of generated features covered by the real manifold:

\[
P=\frac{1}{N_g}\sum_{j=1}^{N_g}
\mathbf{1}\left[\exists i:\|g_j-r_i\|_2\leq\rho_i\right].
\]

Construct analogous radii \(\hat\rho_j\) from generated features. Recall is the fraction of real features covered by the generated manifold:

\[
R=\frac{1}{N_r}\sum_{i=1}^{N_r}
\mathbf{1}\left[\exists j:\|r_i-g_j\|_2\leq\hat\rho_j\right].
\]

### 6.3 Feature-space protocol

The included script uses TorchVision Inception-v3 pretrained on ImageNet and its 2048-dimensional pooled features. CIFAR-10 RGB inputs are resized to 299 × 299 using bilinear interpolation with antialiasing and normalized using ImageNet channel means and standard deviations.

This is a documented internal protocol. It is not numerically interchangeable with every published precision/recall implementation. For a controlled experiment, keep the feature extractor, preprocessing, `k`, and sample count fixed across all checkpoints.

### 6.4 Run precision/recall

```powershell
python scripts/evaluate_precision_recall.py `
  --project-root "C:\path\to\IMAGEGEN-AI-Lesson-07" `
  --checkpoint "C:\path\to\checkpoint_last.pt" `
  --weights ema `
  --num-samples 512 `
  --k 3 `
  --batch-size 4 `
  --device cuda
```

A small sample count is useful for testing the code path but makes the estimate noisy. Increase the number of real and generated samples for serious comparisons.

---

## 7. Evaluation experiment design

### Experiment 08-A — Online versus EMA

Keep the checkpoint and seed fixed. Generate online and EMA grids. Record whether one is more coherent, whether diversity changes, and whether one appears to lag.

### Experiment 08-B — Training progression

Evaluate checkpoints at selected optimization steps (for example 1K, 5K, 10K, 20K, 50K, and 100K if those checkpoints exist). Use identical sample count, seed set, sampler, and metric protocol for every checkpoint.

### Experiment 08-C — Metric triangulation

For each checkpoint, record:

- training loss and rolling mean;
- gradient norm and learning rate;
- fixed-seed sample grid;
- FID implementation, feature dimension, and sample count;
- precision and recall extractor, `k`, and sample count.

Do not optimize solely for FID. A change that improves FID but severely reduces recall may indicate mode collapse or loss of coverage.

### Experiment 08-D — Sampling stability

Generate multiple independent seeds. A single grid is not enough to characterize a stochastic model. Use the same seed list for every checkpoint and weight source.

---

## 8. Result table template

Copy this table into the project experiment log for each evaluation checkpoint.

| Checkpoint step | Weights | Loss window | FID protocol | FID | Precision | Recall | Visual notes |
|---:|---|---:|---|---:|---:|---:|---|
| | online | | | | | | |
| | EMA | | | | | | |

Record environment metadata separately:

- GPU model and VRAM;
- PyTorch and TorchVision versions;
- checkpoint SHA-256;
- random seed(s);
- sampler and number of reverse steps;
- exact command line;
- feature extractor and weight version;
- number of real and generated samples.

---

## 9. Troubleshooting guide

| Symptom | Possible cause | Diagnostic action |
|---|---|---|
| Online grid is noise-like | Too few updates, wrong checkpoint, sampling mismatch, or model failure | Verify checkpoint step; inspect loss; test fixed seeds |
| EMA much noisier than online | EMA lag or stale EMA state | Compare weights; inspect EMA decay and update count |
| Both grids identical | Weights may be nearly identical or loader may select same state | Compare parameter differences and checkpoint keys |
| FID is NaN | Covariance instability or invalid activations | Increase sample count; use float64 accumulators; inspect finite values |
| FID differs greatly across runs | Different samples, feature protocol, or sample count | Freeze all protocol variables and seed list |
| Precision high, recall low | Generator covers a narrow region | Inspect diversity and recall over larger sample sets |
| Recall high, precision low | Generated manifold is broad but includes poor samples | Inspect sample quality and FID together |
| CUDA out of memory | Evaluation batch too large | Reduce `--batch-size` to 1 or 2 |
| Inception weights fail to download | Network/cache issue | Retry with working internet or provision weights in the TorchVision cache |

---

## 10. Research questions and assignments

### Conceptual questions

1. Why can denoising MSE decrease while generated samples remain poor?
2. Why does EMA with a large decay coefficient lag during early training?
3. What assumptions does FID make about Inception feature distributions?
4. Why is FID sensitive to sample count and implementation details?
5. Explain a scenario in which precision rises while recall falls.
6. Why must `k` and feature preprocessing be fixed when comparing precision/recall?
7. Why should test images be used as the reference split for this project's internal evaluation?

### Practical assignments

- [ ] Generate online and EMA grids with the same seed.
- [ ] Run training-log diagnostics on the 1K-step log and the next longer run.
- [ ] Verify the checkpoint step in the generated metadata.
- [ ] Run the 64-feature exploratory FID protocol.
- [ ] Run k-NN precision/recall with `k=3`.
- [ ] Repeat with at least three fixed seeds for qualitative comparison.
- [ ] Create an evaluation table for at least two checkpoints, when available.
- [ ] Record all implementation and environment details.

### Assessment criteria

A successful lesson is not defined by achieving a particular FID threshold. It is defined by producing a reproducible evaluation procedure, correctly interpreting its limitations, and making evidence-based comparisons between checkpoints.

---

## 11. References

1. Heusel, M. et al. (2017). **GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium.** NeurIPS. [Paper](https://proceedings.neurips.cc/paper/2017/hash/8a1d694707eb0fefe65871369074926d-Abstract.html). Introduces FID.
2. Kynkäänniemi, T. et al. (2019). **Improved Precision and Recall Metric for Assessing Generative Models.** NeurIPS. [Paper](https://proceedings.neurips.cc/paper_files/paper/2019/hash/0234c510bc6d908b28c70ff313743079-Abstract.html).
3. TorchMetrics. **Fréchet Inception Distance.** [Documentation](https://lightning.ai/docs/torchmetrics/stable/image/frechet_inception_distance.html).
4. Ho, J. et al. (2020). **Denoising Diffusion Probabilistic Models.** [Paper](https://arxiv.org/abs/2006.11239).
5. PyTorch. **Reproducibility.** [Documentation](https://pytorch.org/docs/stable/notes/randomness.html).

---

## 12. Next lesson

**Lesson 09 — Improving DDPM Sampling: DDIM, Sampling Speed, and Quality–Compute Trade-offs**

The next lesson will investigate fewer-step sampling, deterministic and stochastic sampling trajectories, and the relationship between sampling speed and image quality. We will first establish a fixed evaluation protocol using the tools developed here.

# IMAGEGEN-AI — Lesson 10

## Sampling Quality, Noise-Space Interpolation and Class-Conditional Generation Foundations

**Phase:** Generative-model foundations and controlled experiments  
**Project:** IMAGEGEN-D1  
**Primary framework:** PyTorch  
**Dataset:** CIFAR-10 (32 × 32 RGB)  
**Level:** Advanced undergraduate / early graduate research engineering  
**Code status:** Source authored for this lesson; not executed or tested as requested.

---

## 1. Lesson overview

Lesson 09 introduced DDIM as a faster inference trajectory for an already trained epsilon-prediction model. Lesson 10 adds two research capabilities that build on that foundation:

1. **Noise-space interpolation:** create a continuous sequence between two independent Gaussian starting states and decode the sequence with deterministic DDIM sampling.
2. **Class-conditional generation:** extend the unconditional U-Net with a learned class embedding, train it with labeled CIFAR-10 examples, and introduce classifier-free guidance at inference time.

These are separate experiments. Noise interpolation uses the existing unconditional checkpoint. Class-conditional generation uses a new model/checkpoint type and requires additional training.

### 1.1 Learning objectives

By the end of the lesson, you should be able to:

- distinguish initial-noise interpolation from interpolation in a learned semantic latent space;
- derive linear interpolation and spherical linear interpolation (SLERP);
- explain why DDIM with `eta = 0` is useful for controlled interpolation sequences;
- explain unconditional generation as modelling \(p_\theta(x)\) and conditional generation as modelling \(p_\theta(x\mid y)\);
- add a class embedding to the time-conditioning pathway of a diffusion U-Net;
- use a null-class token and condition dropout during training;
- derive and implement classifier-free guidance;
- explain why an unconditional checkpoint cannot generate class-specific outputs without supervised conditional training;
- design controlled experiments with fixed checkpoints, random seeds, inference steps, and guidance scales.

### 1.2 Prerequisites

- Lessons 01–09, especially DDPM noise prediction, U-Net conditioning, EMA, and DDIM.
- The extracted Lesson 07 source tree and a Lesson 07 checkpoint.
- The extracted Lesson 09 source tree for the unconditional interpolation script.
- Python 3.11, PyTorch, torchvision, NumPy, and PyYAML.
- Familiarity with CIFAR-10 class labels and the normalized image range \([-1,1]\).

---

## 2. Research track A — Interpolation in initial Gaussian noise space

### 2.1 What is being interpolated?

An unconditional pixel-space diffusion model begins generation from a Gaussian tensor:

\[
 z_T \sim \mathcal{N}(0,I), \qquad
 z_T \in \mathbb{R}^{C\times H\times W}.
\]

For IMAGEGEN-D1 at CIFAR-10 resolution, each initial state has shape \([3,32,32]\). Flattening one state gives a vector in \(\mathbb{R}^{3072}\).

Choose two independent starting states:

\[
 z_T^{(a)},z_T^{(b)}\overset{\text{i.i.d.}}{\sim}\mathcal{N}(0,I).
\]

We construct intermediate starting states \(z_T(\lambda)\), then pass each one through the same model and the same deterministic DDIM procedure. The output sequence can reveal how the learned denoising transformation maps nearby or connected noise states to image samples.

**Terminology:** In this lesson, “noise-space interpolation” means interpolation between the initial Gaussian tensors. It does not mean that the pixel-space DDPM has a VAE latent space or a disentangled semantic representation.

### 2.2 Linear interpolation

The linear interpolation path is

\[
 z_{\mathrm{lin}}(\lambda)
 = (1-\lambda)z_T^{(a)}+\lambda z_T^{(b)},
 \qquad \lambda\in[0,1].
\]

It has exact endpoints:

\[
 z_{\mathrm{lin}}(0)=z_T^{(a)},\qquad
 z_{\mathrm{lin}}(1)=z_T^{(b)}.
\]

For independent unit Gaussian coordinates, the variance of one coordinate along this path is

\[
\operatorname{Var}[z_{\mathrm{lin}}(\lambda)]
 = (1-\lambda)^2+\lambda^2.
\]

At the midpoint, this equals \(1/2\), not 1. Thus the midpoint's coordinate distribution has a smaller variance than the standard Gaussian prior. Linear interpolation is easy to understand and useful as a baseline, but intermediate vectors do not generally have the same marginal distribution as the prior.

### 2.3 Spherical linear interpolation (SLERP)

SLERP interpolates along an arc on a hypersphere. For vectors \(a\) and \(b\), define their unit directions and angle:

\[
 u_a=\frac{a}{\|a\|_2},\qquad
 u_b=\frac{b}{\|b\|_2},
\]

\[
 \theta=\arccos\left(\operatorname{clip}(u_a^\top u_b,-1,1)\right).
\]

The spherical direction is

\[
 d(\lambda)=
 \frac{\sin((1-\lambda)\theta)}{\sin\theta}u_a+
 \frac{\sin(\lambda\theta)}{\sin\theta}u_b.
\]

The package interpolates the endpoint radii linearly:

\[
 r(\lambda)=(1-\lambda)\|a\|_2+\lambda\|b\|_2,
\]

and returns

\[
 z_{\mathrm{slerp}}(\lambda)=r(\lambda)d(\lambda).
\]

For nearly parallel endpoints, \(\sin\theta\) becomes very small. The implementation uses normalized linear interpolation as a numerical limiting approximation in that case.

In high dimensions, independent Gaussian vectors tend to have directions close to orthogonal, so spherical interpolation is a useful comparison to linear interpolation. It is not a guarantee of semantic continuity.

### 2.4 Decode the path with deterministic DDIM

Each interpolated state is used as the initial noise tensor for DDIM:

\[
 x_0^{(\lambda)}=\operatorname{DDIMSample}
 \left(z_T(\lambda);\theta,\bar\alpha,\eta\right).
\]

Use \(\eta=0\) for the primary interpolation experiment. With a fixed model and deterministic DDIM, the only changing input across frames is the initial noise state. If \(\eta>0\), additional random noise is injected during the reverse trajectory; this adds another source of variation and makes the interpolation comparison less controlled.

### 2.5 What to expect

A useful interpolation study compares:

- linear noise interpolation;
- spherical noise interpolation;
- the two exact endpoint images;
- fixed inference steps and model weights.

Do not assume that the sequence must morph smoothly from one recognizable object to another. CIFAR-10 is low-resolution, and the model is trained unconditionally. Interpolation may yield gradual colour/texture changes, abrupt semantic changes, or poor intermediate images. Those observations are results, not automatically implementation failures.

---

## 3. Research track B — From unconditional to class-conditional diffusion

### 3.1 Unconditional versus conditional distributions

The unconditional model is trained to approximate the image distribution:

\[
 p_\theta(x).
\]

A class-conditional model learns a distribution conditioned on a class label \(y\):

\[
 p_\theta(x\mid y),\qquad y\in\{0,1,\ldots,9\}.
\]

For CIFAR-10, the class IDs are:

| ID | Class | ID | Class |
|---:|---|---:|---|
| 0 | airplane | 5 | dog |
| 1 | automobile | 6 | frog |
| 2 | bird | 7 | horse |
| 3 | cat | 8 | ship |
| 4 | deer | 9 | truck |

The denoiser now estimates

\[
 \epsilon_\theta(x_t,t,y)\approx\epsilon.
\]

The epsilon-prediction objective remains the same form:

\[
 \mathcal{L}_{\mathrm{simple}}=
 \mathbb{E}_{x_0,y,t,\epsilon}
 \left[
 \|\epsilon-\epsilon_\theta(x_t,t,y)\|_2^2
 \right].
\]

The change is that the class label is now part of the denoiser's input information.

### 3.2 Embedding the class label

A class ID is a discrete integer, not a useful continuous conditioning vector by itself. A learned embedding table maps it to a vector:

\[
 e_y=E(y)\in\mathbb{R}^{d_t}.
\]

Let \(e_t\) be the sinusoidal timestep representation. The Lesson 10 model combines them before the existing time MLP:

\[
 h_{t,y}=\operatorname{MLP}(e_t+e_y).
\]

This combined embedding is supplied to the existing time-conditioned residual blocks. The encoder, decoder, attention blocks, and skip connections remain aligned with the Lesson 07 U-Net.

### 3.3 The null-class token

To train a model that can produce both conditional and unconditional predictions, reserve one extra embedding index:

\[
 y_{\varnothing}=K,
\]

where \(K=10\) for CIFAR-10. The valid data labels remain 0–9; index 10 means “no class condition”.

### 3.4 Classifier-free condition dropout

During training, randomly replace a fraction of labels with the null-class token:

\[
 \tilde y=
 \begin{cases}
 y_{\varnothing}, & \text{with probability }p_{\mathrm{drop}},\\
 y, & \text{otherwise}.
 \end{cases}
\]

The training loss is then

\[
 \mathcal{L}=
 \mathbb{E}_{x_0,y,t,\epsilon,\tilde y}
 \left[
 \|\epsilon-\epsilon_\theta(x_t,t,\tilde y)\|_2^2
 \right].
\]

The model learns to predict noise with and without a supplied class. The configuration uses a starting class-drop probability of 0.1; it is an experiment parameter, not a universal optimum.

### 3.5 Classifier-free guidance at inference

At each denoising step, evaluate the model twice:

\[
 \epsilon_{\mathrm{uncond}}=
 \epsilon_\theta(x_t,t,y_{\varnothing}),
\]

\[
 \epsilon_{\mathrm{cond}}=
 \epsilon_\theta(x_t,t,y).
\]

Combine the predictions:

\[
 \hat\epsilon=
 \epsilon_{\mathrm{uncond}}+
 w\left(\epsilon_{\mathrm{cond}}-\epsilon_{\mathrm{uncond}}\right).
\]

The scale convention in this package is:

- \(w=0\): unconditional estimate;
- \(w=1\): conditional estimate;
- \(w>1\): extrapolation toward stronger condition adherence.

Large guidance values can reduce diversity or create artifacts. Compare several values rather than assuming larger is always better.

### 3.6 Important checkpoint compatibility rule

An unconditional Lesson 07 model has no class embedding and has never been trained with class labels. It cannot become class-conditional merely by passing a class ID at inference.

The Lesson 10 class-conditioned architecture keeps the shared U-Net parameter names aligned with Lesson 07. The optional `--init-from` path loads matching unconditional U-Net weights and leaves a newly initialized class embedding. The model must then be trained/fine-tuned with labeled CIFAR-10 examples so the embedding can learn how labels relate to images.

The class-conditional checkpoint is a separate model type. Use `sample_class_conditional.py`, not the unconditional Lesson 09 sampling script, for it.

---

## 4. Architecture and data flow

### 4.1 Unconditional interpolation path

```text
Gaussian noise A ─┐
                  ├── Linear / SLERP path ── DDIM (eta=0) ── Image sequence
Gaussian noise B ─┘
```

### 4.2 Class-conditional training path

```text
CIFAR-10 image x0 ── forward diffusion ── noisy image xt ─┐
                                                         ├── conditioned U-Net ── predicted noise
CIFAR-10 label y ── random null-label dropout ────────────┘
                                                                   │
True Gaussian noise epsilon ──────────────────────────────────────┴── MSE loss
```

### 4.3 Class-conditional inference path

```text
Requested class y ───────────────┐
                                 ├── conditional epsilon prediction ─┐
Null class y_null ────────────────┘                                   │
                                                                     ├── CFG combine ── DDIM update
Initial Gaussian noise ──────────────────────────────────────────────┘
```

The CFG sampler needs two U-Net predictions per denoising step. Compared with an unconditional single-prediction DDIM step, this increases inference computation.

---

## 5. Code package

### 5.1 Core modules

| File | Purpose |
|---|---|
| `src/imagegen_lesson10/interpolation.py` | Linear interpolation, SLERP, and path generation |
| `src/imagegen_lesson10/conditioning.py` | Class-conditioned U-Net, label dropout, CFG, unconditional weight initialization |
| `src/imagegen_lesson10/sampling.py` | Class-conditioned DDIM sampling with CFG |

### 5.2 Scripts

| File | Purpose |
|---|---|
| `scripts/interpolate_noise.py` | Decode linear/SLERP noise paths using the Lesson 09 DDIM sampler |
| `scripts/train_class_conditional.py` | Train a new labeled CIFAR-10 diffusion model; supports unconditional weight initialization |
| `scripts/sample_class_conditional.py` | Generate requested CIFAR-10 classes from a Lesson 10 conditional checkpoint |

### 5.3 Tests supplied

- `tests/test_interpolation.py`
- `tests/test_conditioning.py`
- `tests/test_class_conditioned_model.py`

These are source files for the user to run. They were not executed for this lesson package.

---

## 6. Execution sequence

Follow the exact commands in `README.md`:

1. Install the CUDA-compatible PyTorch build and the remaining requirements.
2. Generate one SLERP interpolation strip from the existing unconditional checkpoint.
3. Generate a linear interpolation strip using the same endpoint seeds and checkpoint.
4. Compare the two strips, keeping `eta=0` and all other settings fixed.
5. Once the unconditional baseline checkpoint is sufficiently trained, initialize the class-conditioned U-Net from it.
6. Train the separate class-conditioned model on labeled CIFAR-10.
7. Generate class grids at guidance scales 0, 1, 2, and 3.
8. Record the settings and observations in `docs/experiment_log_template.md`.

For the 6 GB RTX 4050, the supplied class-conditional configuration starts with micro-batch 2 and accumulation 4. Sampling begins with batch 1. Reduce these values if the GPU reports out-of-memory errors.

---

## 7. Controlled experiment matrix

### Experiment A — interpolation method

| Variable | Fixed / changed |
|---|---|
| Checkpoint | Fixed |
| Weights | Fixed (EMA or online) |
| Endpoint seeds | Fixed |
| DDIM steps | Fixed at 50 initially |
| Eta | Fixed at 0 |
| Interpolation | Linear vs SLERP |

Questions:

1. Do intermediate frames change gradually in colour and texture?
2. Are there abrupt semantic changes?
3. Does one method produce more coherent intermediates?
4. Do both endpoints match the same decoded endpoint images when run with identical settings?

### Experiment B — guidance scale

| Variable | Fixed / changed |
|---|---|
| Conditional checkpoint | Fixed |
| Class IDs | Fixed |
| Initial seed | Fixed for each class comparison |
| DDIM steps | Fixed at 50 initially |
| Eta | Fixed at 0 |
| Guidance scale | 0, 1, 2, 3 |

Questions:

1. Does guidance improve class recognizability?
2. Does high guidance reduce sample diversity?
3. Are some CIFAR-10 classes harder to condition than others?
4. Do online and EMA weights behave differently?

### Experiment C — conditional initialization

Compare training from random initialization against initialization from a well-trained unconditional checkpoint. Keep the class-conditioned architecture, dataset, optimizer, label-drop probability, batch size, and training-step budget fixed. The initialization checkpoint must be sufficiently trained; a weak/noisy 1K-step checkpoint is not a meaningful pretrained baseline.

---

## 8. Research limitations and interpretation

- CIFAR-10 is a low-resolution benchmark; it is appropriate for validating fundamentals, not a demonstration of modern high-resolution text-to-image capability.
- Noise-space interpolation is not guaranteed to be semantic or perceptually smooth.
- A decreasing epsilon MSE loss does not by itself prove high-quality samples.
- Class-conditional quality requires both successful optimization and valid condition handling.
- Guidance scale trades off condition adherence and diversity; inspect samples rather than relying on one number.
- A class-conditioned model is not a text-to-image model. Text conditioning requires a separate text encoder, data pipeline, and training design.

---

## 9. Research reading

1. Song, Meng & Ermon (2020; ICLR 2021), **Denoising Diffusion Implicit Models**. https://arxiv.org/abs/2010.02502
2. Ho, Jain & Abbeel (2020), **Denoising Diffusion Probabilistic Models**. https://arxiv.org/abs/2006.11239
3. Ho & Salimans (2022), **Classifier-Free Diffusion Guidance**. https://arxiv.org/abs/2207.12598
4. Nichol & Dhariwal (2021), **Improved Denoising Diffusion Probabilistic Models**. https://arxiv.org/abs/2102.09672

### Suggested reading order

- DDIM: method and deterministic sampling sections.
- DDPM: forward process and reverse parameterization sections.
- Classifier-Free Guidance: conditional/unconditional joint training and guidance equation.

---

## 10. Lesson completion criteria

- [ ] Generate a linear interpolation strip.
- [ ] Generate a SLERP interpolation strip with identical endpoint seeds.
- [ ] Explain why `eta=0` is used for the primary interpolation experiment.
- [ ] Explain the difference between noise space and a learned semantic latent space.
- [ ] Explain how a null-class label is represented.
- [ ] Explain why the unconditional checkpoint requires further labeled training.
- [ ] Train a class-conditioned checkpoint.
- [ ] Generate at least three CIFAR-10 classes at more than one guidance scale.
- [ ] Record a controlled comparison in the experiment log.

**Next research direction:** text conditioning and image-text representation learning. A class-conditioned CIFAR-10 model is the bridge to understanding conditioning, not a shortcut to a text-to-image system.

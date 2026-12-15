# IMAGEGEN-AI — Lesson 03

## Diffusion Objectives and Noise Prediction

| Field | Specification |
|---|---|
| Programme | IMAGEGEN-AI: Research-Grade Image Generation Model |
| Phase | 01 — Mathematical Foundations |
| Lesson | 03 |
| Level | Advanced undergraduate / early graduate research |
| Primary framework | PyTorch |
| Primary model family | Denoising Diffusion Probabilistic Models (DDPM) |
| Prediction parameterization | Gaussian-noise prediction (`epsilon`) |
| Main deliverable | A tested, model-agnostic DDPM objective module |
| Hardware target | Windows, Python 3.11, NVIDIA RTX 4050 Laptop GPU, 6 GB VRAM |

> **Research purpose.** This lesson connects the probabilistic reverse process from Lesson 02 to a trainable neural-network objective. By the end, the project will have a tested implementation of the simplified epsilon-prediction loss and the corresponding theta-dependent Gaussian-KL weighting term.

---

## 1. Lesson Overview

A diffusion model is trained to reverse a sequence of controlled corruption steps. The forward process is fixed and analytically tractable; the reverse process is represented by a parameterized neural network. The central training question is therefore:

**What should the neural network predict, and what mathematical objective should train it to make that prediction?**

This lesson derives the answer for the original DDPM epsilon-prediction parameterization. It distinguishes three objects that are often conflated:

1. The **variational objective** derived from a likelihood lower bound.
2. The **weighted denoising/noise-regression terms** that arise inside that bound.
3. The **simplified uniform-timestep epsilon MSE** used in the DDPM training algorithm.

The simplified objective is deliberately not described as identical to the complete negative ELBO. That distinction matters for likelihood interpretation, learned reverse variances, and later research experiments.

### Learning objectives

By the end of this lesson, you should be able to:

- Write the joint forward and learned reverse distributions of a DDPM.
- Decompose the negative ELBO into terminal-prior, reverse-step KL, and decoder terms.
- Derive the tractable forward posterior `q(x_{t-1} | x_t, x_0)`.
- Derive the epsilon-parameterized reverse mean.
- Derive the timestep-dependent coefficient multiplying epsilon MSE in a Gaussian KL term.
- Explain why the simplified DDPM objective samples timesteps uniformly and removes this coefficient.
- Implement epsilon prediction, clean-image reconstruction, reverse-mean reconstruction, and training loss in PyTorch.
- Verify the implementation with unit tests and a gradient-flow smoke test.

### Prerequisites

- Lesson 01: tensors, Gaussian noise, and the diffusion intuition.
- Lesson 02: beta/alpha schedules, cumulative products, and the closed-form forward sample.
- Basic conditional probability, Gaussian distributions, KL divergence, and PyTorch autograd.

---

## 2. Notation and Indexing Convention

The mathematical paper convention uses timesteps `t = 1, ..., T`, with `x_0` denoting the clean image. Python tensors are zero-indexed. In this project:

| Paper notation | Python code index | Meaning |
|---|---:|---|
| `x_0` | — | Clean image; not a diffusion transition |
| `x_1` | `t = 0` | Image after the first noising transition |
| `x_2` | `t = 1` | Image after the second noising transition |
| `x_T` | `t = T - 1` | Final highly corrupted sample |

Every function in this lesson that accepts a tensor `t` expects **zero-based integer indices** in the range `[0, T-1]`. The model receives the same zero-based indices. If you compare an implementation with a paper equation, convert between the two conventions explicitly.

### Core definitions

\[
\alpha_t = 1-\beta_t, \qquad
\bar\alpha_t = \prod_{s=1}^{t}\alpha_s.
\]

The forward transition is:

\[
q(x_t\mid x_{t-1}) =
\mathcal N\left(\sqrt{\alpha_t}x_{t-1},\,\beta_t I\right).
\]

The closed-form marginal is:

\[
q(x_t\mid x_0) =
\mathcal N\left(\sqrt{\bar\alpha_t}x_0,
(1-\bar\alpha_t)I\right),
\]

or equivalently:

\[
x_t = \sqrt{\bar\alpha_t}x_0+
\sqrt{1-\bar\alpha_t}\,\epsilon,
\qquad \epsilon\sim\mathcal N(0,I).
\tag{1}
\]

Equation (1) is implemented by `q_sample` in `code/diffusion_objective.py`.

---

## 3. The Learned Reverse Process

The generative model begins from a tractable prior and applies a learned reverse Markov chain:

\[
p_\theta(x_{0:T}) = p(x_T)
\prod_{t=1}^{T}p_\theta(x_{t-1}\mid x_t),
\]

with the standard prior:

\[
p(x_T)=\mathcal N(0,I).
\]

For the fixed-variance DDPM considered here, each learned reverse transition is Gaussian:

\[
p_\theta(x_{t-1}\mid x_t) =
\mathcal N\left(\mu_\theta(x_t,t),\sigma_t^2 I\right).
\tag{2}
\]

The neural network parameterizes the mean. In the original fixed-variance formulation, `sigma_t^2` is a chosen schedule, commonly `beta_t` or the forward posterior variance `tilde_beta_t`. The variance is not learned in this lesson.

### Why a neural network is needed

The forward conditional `q(x_t | x_{t-1})` is known by construction. The reverse conditional conditioned only on `x_t`, however, depends on the data distribution and is not directly available in closed form. The tractable posterior `q(x_{t-1} | x_t, x_0)` can be derived when the clean image is known during training. The model learns a reverse transition that approximates this posterior without access to `x_0` at generation time.

---

## 4. Variational Objective: From Likelihood to Trainable Terms

We want to maximize the data likelihood `p_theta(x_0)`. The latent trajectory `x_1, ..., x_T` makes its exact marginalization difficult, so DDPMs use a variational lower bound. Equivalently, minimize the negative ELBO.

The forward trajectory distribution factorizes as:

\[
q(x_{1:T}\mid x_0)=\prod_{t=1}^{T}q(x_t\mid x_{t-1}).
\]

The negative variational bound can be decomposed as:

\[
\mathcal L_{\mathrm{VLB}} =
\underbrace{D_{\mathrm{KL}}\!\left(q(x_T\mid x_0)\,\|\,p(x_T)\right)}_{\mathcal L_T}
+
\sum_{t=2}^{T}
\underbrace{\mathbb E_q\!\left[
D_{\mathrm{KL}}\!\left(
q(x_{t-1}\mid x_t,x_0)\,\|\,
p_\theta(x_{t-1}\mid x_t)
\right)\right]}_{\mathcal L_{t-1}}
+
\underbrace{\mathbb E_q[-\log p_\theta(x_0\mid x_1)]}_{\mathcal L_0}.
\tag{3}
\]

Interpretation:

- `L_T` matches the final forward marginal to the chosen prior. With a fixed forward schedule and fixed prior, this term does not train the reverse network parameters `theta`.
- The sum of KL terms trains the reverse transitions for paper timesteps `t >= 2`.
- `L_0` is a decoder/reconstruction likelihood term for the final step from `x_1` to `x_0`. It is not simply another regular Gaussian KL term with a nonzero posterior variance.

**Important boundary:** In code, the first reverse boundary is `t_index == 0`, which corresponds to paper timestep `t=1` and the decoder term `L_0`. The Gaussian-KL weighting helper in this lesson deliberately assigns this index zero weight and documents that it is not computing the complete VLB.

---

## 5. Deriving the Forward Posterior

The forward posterior conditioned on both `x_t` and `x_0` is analytically tractable:

\[
q(x_{t-1}\mid x_t,x_0) =
\mathcal N\left(\tilde\mu_t(x_t,x_0),
\tilde\beta_t I\right).
\tag{4}
\]

Its variance is:

\[
\tilde\beta_t =
\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t.
\tag{5}
\]

Its mean is:

\[
\tilde\mu_t(x_t,x_0)=
\frac{\sqrt{\bar\alpha_{t-1}}\beta_t}
{1-\bar\alpha_t}x_0
+
\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}
{1-\bar\alpha_t}x_t.
\tag{6}
\]

Equation (6) is a weighted combination of the clean image and the current noisy state. The weights depend only on the predefined schedule.

### Boundary condition

At paper timestep `t=1`, `bar_alpha_0 = 1`. Therefore:

\[
\tilde\beta_1=0, \qquad
\tilde\mu_1=x_0.
\]

The posterior is a point mass at the clean image. In the Python code this is `t_index == 0`. The implementation sets this posterior variance to exactly zero to avoid floating-point residue at the boundary.

The implementation is `q_posterior(x0, x_t, t, schedule)`.

---

## 6. Epsilon Parameterization of the Reverse Mean

A reverse network could predict the posterior mean directly, or predict a clean-image estimate, or predict the noise used in the forward process. DDPM uses a noise-prediction parameterization.

From Equation (1):

\[
\epsilon =
\frac{x_t-\sqrt{\bar\alpha_t}x_0}
{\sqrt{1-\bar\alpha_t}}.
\]

Rearrange it to express the clean image in terms of the noisy image and noise:

\[
x_0 =
\frac{x_t-\sqrt{1-\bar\alpha_t}\epsilon}
{\sqrt{\bar\alpha_t}}.
\tag{7}
\]

Substitute Equation (7) into the posterior mean in Equation (6), then collect the coefficient of `x_t` and the coefficient of `epsilon`. The result simplifies to:

\[
\tilde\mu_t(x_t,x_0)=
\frac{1}{\sqrt{\alpha_t}}
\left(
 x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon
\right).
\tag{8}
\]

The model replaces the unknown sampled noise with its prediction:

\[
\boxed{
\mu_\theta(x_t,t)=
\frac{1}{\sqrt{\alpha_t}}
\left(
 x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}
 \epsilon_\theta(x_t,t)
\right).
}
\tag{9}
\]

Equation (9) is the epsilon-parameterized reverse mean implemented by `model_mean_from_epsilon`.

### Reconstructing the clean image

Given a network prediction `epsilon_pred`, the model's estimate of the clean image is:

\[
\hat x_0(x_t,t)=
\frac{x_t-\sqrt{1-\bar\alpha_t}\epsilon_\theta(x_t,t)}
{\sqrt{\bar\alpha_t}}.
\tag{10}
\]

This is implemented by `predict_x0_from_epsilon`. It is useful for diagnostics and later sampling, but it is not the target used by the simple epsilon loss in this lesson.

---

## 7. From the Gaussian KL to a Weighted Noise-Prediction Error

For two Gaussians with fixed covariance `sigma_t^2 I`, the part of the KL divergence that depends on their means is:

\[
D_{\mathrm{KL}}\big(\mathcal N(\mu_q,\sigma_t^2 I)
\,\|\,\mathcal N(\mu_\theta,\sigma_t^2 I)\big)
=
\frac{1}{2\sigma_t^2}\|\mu_q-\mu_\theta\|_2^2
\]

when the covariance matrices are identical. More generally, for a fixed model variance and a fixed target posterior variance, the covariance contribution is independent of `theta`; the theta-dependent contribution is the same mean-error expression scaled by `1/(2 sigma_t^2)`.

From Equations (8) and (9):

\[
\tilde\mu_t-\mu_\theta=
\frac{\beta_t}
{\sqrt{\alpha_t}\sqrt{1-\bar\alpha_t}}
\left(\epsilon_\theta-\epsilon\right).
\]

Squaring and substituting into the Gaussian mean-error term gives the timestep-dependent coefficient:

\[
\boxed{
w_t=\frac{\beta_t^2}
{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}.
}
\tag{11}
\]

Thus, up to terms independent of `theta`, a reverse-step Gaussian KL term is a weighted epsilon regression error:

\[
\mathcal L_{t-1}^{(\theta)}
\propto
\mathbb E_{x_0,\epsilon}
\left[w_t\left\|
\epsilon-\epsilon_\theta(x_t,t)
\right\|_2^2\right].
\tag{12}
\]

The value of `sigma_t^2` depends on the chosen fixed reverse variance convention. The code supports `variance_type="beta"` and `variance_type="posterior"` for this coefficient. The first paper timestep is excluded from this Gaussian-KL weighting because its contribution is the decoder term `L_0`.

### Why this derivation matters

It establishes that noise prediction is not an arbitrary engineering trick. With the chosen reverse-mean parameterization, the variational Gaussian KL terms reduce to weighted noise-regression losses. This gives a clean neural-network target: the exact Gaussian noise tensor sampled when constructing `x_t`.

---

## 8. The Simplified DDPM Objective

The original DDPM training algorithm uses a simplified objective:

\[
\boxed{
\mathcal L_{\mathrm{simple}}=
\mathbb E_{t\sim\mathrm{Uniform}\{1,\ldots,T\},
 x_0\sim q(x_0),\epsilon\sim\mathcal N(0,I)}
\left[
\left\|
\epsilon-\epsilon_\theta\left(
\sqrt{\bar\alpha_t}x_0+
\sqrt{1-\bar\alpha_t}\epsilon,t
\right)
\right\|_2^2
\right].
}
\tag{13}
\]

The optimization step is:

1. Draw a clean training image `x0`.
2. Draw a timestep uniformly from `1, ..., T`.
3. Draw Gaussian noise `epsilon` with the same shape as `x0`.
4. Construct `x_t` using the closed-form forward equation.
5. Predict the noise with `epsilon_theta(x_t, t)`.
6. Minimize the mean-squared error between the prediction and the sampled noise.

The simplified objective omits the timestep-dependent coefficient in Equation (11) and does not directly optimize the complete VLB. It is a reweighted objective selected for sample quality and practical optimization. It should not be reported as exact maximum-likelihood training or a direct estimate of the full negative ELBO.

### Why uniform timestep sampling?

Uniform sampling provides stochastic estimates of an objective that gives equal sampling probability to each discrete noise level. Each minibatch contains a mixture of corruption severities over training. In a finite-capacity network with shared parameters across timesteps, changing timestep weights changes the relative optimization emphasis across noise levels.

### What does MSE mean here?

The target is **the sampled noise tensor**, not the clean image and not a class label:

\[
\mathcal L_{\epsilon}=\frac{1}{B}\sum_{i=1}^{B}
\frac{1}{C H W}\sum_{c,h,w}
\left(\epsilon_{i,c,h,w}-
\epsilon_{\theta,i,c,h,w}\right)^2.
\]

The implementation averages over image dimensions per example and then over the batch. This scaling is convenient for stable reporting and optimization; a sum-reduction convention changes the numerical loss scale.

### Important statistical interpretation

At a fixed noisy input and timestep, the MSE-optimal deterministic predictor is the conditional expectation of the training noise given the model's input and timestep. The network is not guaranteed to recover the particular sampled noise realization exactly, because different clean-image/noise pairs can be compatible with the same noisy observation. The sampled noise is the supervised regression target; the learned function approximates its conditional mean under the training distribution.

---

## 9. Prediction Parameterizations: A Short Comparison

| Parameterization | Network output | Typical reconstruction |
|---|---|---|
| Epsilon prediction | `epsilon_theta(x_t, t)` | Recover `x0` using Equation (10) |
| Clean-image prediction | `x0_theta(x_t, t)` | Convert to epsilon using the forward equation |
| Reverse-mean prediction | `mu_theta(x_t, t)` | Directly predict a reverse Gaussian mean |

This project uses epsilon prediction as the first baseline because it follows the original DDPM simplified objective. Alternative parameterizations will be treated as controlled experiments later, not mixed into the initial baseline.

---

## 10. Implementation Architecture

The code package separates mathematical operations from the model architecture:

```text
lesson-03/
├── lesson-03.md
├── README.md
├── requirements.txt
├── configs/
│   └── ddpm_objective.yaml
├── code/
│   ├── diffusion_objective.py
│   └── train_objective_demo.py
├── tests/
│   └── test_diffusion_objective.py
└── outputs/
    ├── objective_weight_plot.png
    └── objective_weight_summary.csv
```

### Module responsibilities

| File | Responsibility |
|---|---|
| `diffusion_objective.py` | Schedule buffers, forward sampling, posterior formulas, parameter conversion, epsilon loss, VLB weights |
| `train_objective_demo.py` | Minimal timestep-conditioned CNN and optimizer integration smoke test |
| `test_diffusion_objective.py` | Mathematical identities, boundary checks, shape checks, and gradient-flow tests |
| `ddpm_objective.yaml` | Reproducible experiment settings |

The tiny CNN in `train_objective_demo.py` is **not** the final research architecture. It exists only to prove that the objective connects correctly to a differentiable model. The custom U-Net is developed in the architecture phase.

---

## 11. Environment Setup

The development target is Windows, Python 3.11, PyTorch, and CUDA on an RTX 4050 Laptop GPU with 6 GB VRAM.

Create and activate a virtual environment from the extracted lesson directory:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install a PyTorch build compatible with the CUDA driver/runtime available on the machine. Use the official selector rather than copying a CUDA wheel command intended for a different environment:

- <https://pytorch.org/get-started/locally/>

Then install this lesson's additional requirements:

```powershell
pip install -r requirements.txt
```

Verify the device:

```powershell
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU mode')"
```

---

## 12. Running the Experiments

Run commands from the extracted `IMAGEGEN-AI-Lesson-03` directory.

### Experiment 01 — Unit tests

```powershell
pytest -q
```

Expected result: all tests pass. Tests validate algebraic identities and gradient flow; they do not establish image-generation quality.

### Experiment 02 — Synthetic objective smoke test

```powershell
python code/train_objective_demo.py --dataset synthetic --steps 10 --batch-size 8
```

This verifies forward noising, model invocation, loss calculation, backpropagation, optimizer update, and checkpoint serialization. Synthetic images are random tensors; the resulting checkpoint is **not** a meaningful generative model.

### Experiment 03 — CIFAR-10 objective smoke test

```powershell
python code/train_objective_demo.py --dataset cifar10 --steps 100 --batch-size 8
```

The first run downloads CIFAR-10. The demonstration trains a small CNN for only a limited number of iterations. It is intended to verify the real-data path and should not be presented as a completed DDPM or a quality benchmark.

### Experiment 04 — Use the loss in a future U-Net training loop

The model contract is:

```python
predicted_noise = model(x_t, t)
```

where `x_t` has shape `[B, C, H, W]`, `t` is a `torch.long` tensor with shape `[B]` and values in `[0, T-1]`, and the output shape equals the input shape.

Then:

```python
loss = epsilon_prediction_loss(model, clean_images, schedule)
loss.backward()
optimizer.step()
```

This keeps the objective independent of the chosen U-Net implementation.

---

## 13. Expected Results and Diagnostics

### Correctness expectations

- `q_sample` returns a noisy tensor with the same shape as the clean input and returns the noise target used to create it.
- With the exact sampled noise, `predict_x0_from_epsilon` reconstructs the original clean tensor up to floating-point tolerance.
- With the exact sampled noise, `model_mean_from_epsilon` matches the analytical posterior mean for timesteps whose Gaussian reverse KL term is defined.
- At the first reverse boundary (code index zero), the posterior mean equals `x0` and the posterior variance is exactly zero.
- The simple epsilon objective is scalar by default and produces gradients for model parameters.

### Training diagnostics to record

For each real training run, record:

- Experiment ID and source-code commit/hash.
- Dataset split and preprocessing.
- Schedule family and exact beta settings.
- Number of timesteps and timestep-sampling distribution.
- Prediction parameterization and loss reduction convention.
- Batch size, optimizer, learning rate, precision, and random seed.
- Training loss and per-timestep-bin noise MSE.
- GPU model, VRAM use, runtime, and checkpoint identity.

Do not interpret a falling training noise MSE alone as proof of good generated samples. Sample quality and distribution coverage require a later sampling/evaluation pipeline.

---

## 14. Numerical and Implementation Considerations

1. **Zero-based versus one-based timesteps:** convert deliberately. The code's `t=0` is paper `t=1`.
2. **Broadcasting:** schedule coefficients must be reshaped to `[B, 1, 1, 1]` for image tensors, or the equivalent number of singleton dimensions for arbitrary tensor rank.
3. **Boundary posterior:** `tilde_beta_1 = 0`; do not take its logarithm or divide by it in a Gaussian KL implementation.
4. **The decoder term:** the complete VLB needs a treatment of `L_0`; the weighted Gaussian-KL helper in this lesson does not supply that likelihood term.
5. **Fixed reverse variance:** the epsilon-MSE objective here assumes a fixed variance convention. Learned variance requires additional parameterization and objective handling.
6. **Loss scaling:** report whether the squared error is summed or averaged over channels and pixels.
7. **Precision:** begin with FP32 for mathematical debugging. Mixed precision can be tested after the objective passes unit tests.
8. **Input normalization:** the demo maps CIFAR-10 images to `[-1, 1]`, consistent with the first project baseline.
9. **Reproducibility:** set and record seeds, but do not assume bitwise-identical results across hardware and library versions.
10. **VRAM:** use small batches for the smoke test. The later U-Net's channel counts and activation memory will determine the actual training batch size.

---

## 15. Research Questions

Answer these in your research log, using equations and experiments where possible.

1. Why is `q(x_{t-1} | x_t, x_0)` tractable even though `q(x_{t-1} | x_t)` is generally not available in closed form for an arbitrary data distribution?
2. Derive Equation (8) from Equation (6) and the forward marginal reparameterization. Show every coefficient simplification.
3. Why does the timestep-dependent coefficient in Equation (11) depend on the fixed reverse variance `sigma_t^2`?
4. Why is `L_0` treated separately from the Gaussian KL terms at paper timesteps `t >= 2`?
5. In what sense is `L_simple` a reweighted objective rather than the complete negative ELBO?
6. What changes when a network predicts `x0` instead of `epsilon`?
7. What is the statistical meaning of the MSE-optimal predictor when multiple training pairs can lead to the same noisy observation?
8. How might uniform timestep sampling affect optimization when one finite-capacity neural network shares parameters across all timesteps?
9. Which additional terms or parameterizations are required if the reverse variance is learned?
10. Design an experiment to compare the simple objective and a correctly importance-weighted variational objective without changing the network architecture or dataset.

---

## 16. Assignments and Assessment

### Assignment A — Derivation notebook

Create `notebooks/03_objective_derivation.ipynb` or a Markdown derivation file that independently derives:

- The forward posterior mean and variance.
- The epsilon-parameterized reverse mean.
- The KL mean-error coefficient.
- The simplified epsilon objective.

Every symbol must be defined and the timestep convention must be stated.

### Assignment B — Implementation verification

Run the tests and add at least two tests of your own:

- A test for a different batch size and image resolution.
- A test that invalid timestep indices are rejected.

### Assignment C — Objective comparison

Use a fixed schedule and evaluate the coefficient curve for both supported fixed-variance conventions:

- `sigma_t^2 = beta_t`
- `sigma_t^2 = tilde_beta_t`

Explain why the curves differ. Do not compare raw loss magnitudes without accounting for their weighting and reduction conventions.

### Assignment D — Research memo

Write a 500–800 word memo answering:

**Why did DDPM adopt a simplified noise-prediction objective, and what scientific claims can and cannot be made from optimizing it?**

Include at least one limitation and one proposed controlled experiment.

### Completion criteria

- Mathematical derivations are correct and independently explained.
- Tests pass on CPU; CUDA verification is recorded if available.
- The objective demo completes a forward/backward/optimizer step.
- The research memo distinguishes the simplified objective from the complete VLB.
- Experiment settings and observations are reproducibly recorded.

---

## 17. Lesson Deliverables

After completing this lesson, the IMAGEGEN-AI repository should contain:

- A model-agnostic DDPM epsilon objective module.
- Forward/reverse parameter conversion helpers.
- Analytical posterior and variance calculations.
- A weighted Gaussian-KL epsilon term for paper timesteps `t >= 2`.
- A simple uniform-timestep epsilon-MSE objective.
- Automated tests for key mathematical identities and gradients.
- A small model integration smoke test.
- A completed mathematical derivation and research memo.

**Milestone 03:** The project can train a neural network to predict the noise added to an image at a randomly sampled diffusion timestep. The next major engineering task is to build the custom time-conditioned U-Net that will serve as the actual noise predictor.

---

## 18. References

1. Ho, J., Jain, A., & Abbeel, P. (2020). **Denoising Diffusion Probabilistic Models.** *Advances in Neural Information Processing Systems 33.* The foundational DDPM paper; see the variational-bound decomposition, reverse-mean parameterization, and simplified objective. https://arxiv.org/abs/2006.11239
2. Nichol, A. Q., & Dhariwal, P. (2021). **Improved Denoising Diffusion Probabilistic Models.** *Proceedings of the 38th International Conference on Machine Learning*, 139, 8162–8171. Extends DDPM with improved schedules, learned reverse variances, and a hybrid objective. https://arxiv.org/abs/2102.09672
3. PyTorch Documentation. **Autograd and automatic differentiation.** https://docs.pytorch.org/docs/stable/autograd.html
4. PyTorch Documentation. **torch.nn.functional.mse_loss.** https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.mse_loss.html

### Citation and reproduction note

The mathematical baseline in this lesson follows the fixed-variance epsilon-prediction formulation of Ho et al. (2020). The cosine schedule option is included as a secondary comparison informed by Nichol and Dhariwal (2021); it is not a claim that every schedule in this package exactly reproduces that paper's full experimental setup. Record schedule parameters explicitly in any reproduction report.

---

**End of Lesson 03 — Diffusion Objectives and Noise Prediction**

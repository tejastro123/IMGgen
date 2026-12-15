# IMAGEGEN-AI — Lesson 02

## Mathematics of Diffusion Models: Probability, Markov Chains, Gaussian Transitions, and Noise Schedules

| Metadata | Value |
|---|---|
| Project | IMAGEGEN-AI |
| Phase | 01 — Mathematical Foundations |
| Lesson | 02 |
| Level | Advanced undergraduate / introductory graduate research |
| Estimated study time | 3–4 hours |
| Primary framework | PyTorch |
| Hardware target | NVIDIA RTX 4050 Laptop GPU, 6 GB VRAM; CPU is also supported |
| Model family | Denoising Diffusion Probabilistic Models (DDPM) |
| Practical output | Tested forward-process implementation and configurable noise scheduler |
| Prerequisites | Lesson 01; Python; tensors; basic calculus, linear algebra, and probability |

---

## 1. Lesson overview

This lesson develops the mathematical machinery used by discrete-time diffusion models. We move from scalar probability to multivariate Gaussian transitions, then construct a Markov chain that gradually corrupts a data sample. We derive the closed-form marginal distribution at an arbitrary timestep, derive the exact forward posterior conditioned on the clean image, and implement the corresponding coefficients in PyTorch.

The practical goal is **not** to train a neural network yet. It is to make the forward process mathematically trustworthy. The scheduler developed here will later be reused by the U-Net, training loop, loss function, and reverse sampler.

### 1.1 Learning objectives

By the end of the lesson, you should be able to:

1. Distinguish joint, marginal, and conditional probability distributions.
2. Apply the probability chain rule and Bayes' rule to diffusion variables.
3. Explain the Markov assumption in a discrete diffusion process.
4. Interpret an isotropic multivariate Gaussian as a distribution over image tensors.
5. Derive the one-step forward transition kernel.
6. Derive the closed-form marginal \(q(x_t\mid x_0)\).
7. Derive the posterior \(q(x_{t-1}\mid x_t,x_0)\), including its mean and variance.
8. Explain linear and cosine schedules, cumulative signal retention, and nominal SNR.
9. Implement, test, and visualize a noise scheduler without relying on a diffusion library.
10. Identify numerical and indexing errors that commonly break diffusion implementations.

### 1.2 Deliverables

The lesson package contains:

- `lesson-02.md` — this document.
- `code/noise_scheduler.py` — linear/cosine schedules, forward sampling, posterior coefficients, and SNR utilities.
- `code/gaussian_process.py` — reproducible Gaussian-noise and distribution diagnostics.
- `code/diffusion_experiment.py` — CIFAR-10 forward-diffusion visualization.
- `code/compare_schedules.py` — comparison of schedules, cumulative signal retention, and nominal SNR.
- `tests/test_noise_scheduler.py` — unit tests for mathematical and implementation invariants.
- `configs/ddpm_cifar10.yaml` — the initial experiment configuration.
- `requirements.txt` and `README.md` — setup and execution instructions.

---

## 2. Notation and time-indexing convention

Diffusion literature commonly labels the clean image as \(x_0\), followed by noisy states \(x_1,\ldots,x_T\). Our code uses a zero-based Python index for arrays of length \(T\): `t=0` selects the first transition, which corresponds to mathematical state \(x_1\).

| Mathematical notation | Code interpretation |
|---|---|
| \(x_0\) | Clean image tensor; not a scheduler array index |
| \(x_t\), \(1\leq t\leq T\) | Noisy image after mathematical transition \(t\) |
| `t=0` | First noising transition; mathematical state \(x_1\) |
| `t=T-1` | Last noising transition; mathematical state \(x_T\) |
| \(\beta_t\) | Variance for mathematical transition \(t\); code index `t-1` |
| \(\bar\alpha_t\) | Cumulative product through mathematical transition \(t\) |
| \(\bar\alpha_0=1\) | Convention for the clean state before any transition |

This distinction is essential. In code, `scheduler.num_steps == T`, and valid timestep indices are integers in `[0, T-1]`. When we write equations below, we use paper-style mathematical timesteps `1,...,T`, unless explicitly stated otherwise.

### 2.1 Core symbols

| Symbol | Definition |
|---|---|
| \(x_0\) | Clean data sample, such as an RGB image |
| \(x_t\) | Sample after \(t\) forward noising transitions |
| \(T\) | Number of forward transitions |
| \(\beta_t\) | Forward noise variance at transition \(t\) |
| \(\alpha_t\) | Signal-retention factor, \(1-\beta_t\) |
| \(\bar\alpha_t\) | Cumulative signal-retention factor, \(\prod_{s=1}^{t}\alpha_s\) |
| \(\epsilon\) | Standard Gaussian noise, \(\mathcal N(0,I)\) |
| \(q\) | Fixed forward-process distribution |
| \(p_\theta\) | Learned reverse-process distribution, parameterized by \(\theta\) |
| \(I\) | Identity covariance matrix of the appropriate dimension |

---

## 3. Probability foundations for diffusion

A diffusion process is a probabilistic model over a sequence of random variables. It is therefore useful to be precise about the distributions being discussed.

### 3.1 Random variables and image-valued random variables

A random variable maps an outcome in a probability space to a value. For an image model, one sample can be flattened into a vector in \(\mathbb R^D\), where \(D=H\times W\times C\), or retained as a tensor in \(\mathbb R^{C\times H\times W}\). The tensor representation changes how operations are implemented, not the underlying probability theory.

For a CIFAR-10 image, \(C=3\), \(H=W=32\), so \(D=3072\). A batch of \(B\) images has shape:

\[
X\in\mathbb R^{B\times C\times H\times W}.
\]

A distribution over images is a distribution over this high-dimensional space.

### 3.2 Joint, marginal, and conditional distributions

For two random variables \(X\) and \(Y\):

- **Joint distribution**: \(p(x,y)\), describing them together.
- **Marginal distribution**: \(p(x)=\int p(x,y)\,dy\), describing \(X\) after integrating out \(Y\).
- **Conditional distribution**: \(p(y\mid x)\), describing \(Y\) given a value of \(X\).

The probability chain rule gives:

\[
p(x_1,\ldots,x_T\mid x_0)
=\prod_{t=1}^{T}p(x_t\mid x_{0:t-1}).
\]

A first-order Markov assumption simplifies this to:

\[
q(x_{1:T}\mid x_0)
=\prod_{t=1}^{T}q(x_t\mid x_{t-1}).
\]

The symbol \(x_{0:t-1}\) denotes the sequence \((x_0,x_1,\ldots,x_{t-1})\).

### 3.3 Bayes' rule

Bayes' rule relates a posterior, likelihood, and prior:

\[
p(a\mid b)=\frac{p(b\mid a)p(a)}{p(b)},
\]

when the denominator is nonzero. It will help us derive the exact forward posterior \(q(x_{t-1}\mid x_t,x_0)\). Importantly, this posterior is conditioned on the original clean sample \(x_0\); it is not the learned reverse model \(p_\theta(x_{t-1}\mid x_t)\).

### 3.4 Why this distinction matters

The forward process is deliberately specified by us, so its transition distributions and posterior conditioned on \(x_0\) can be calculated analytically. During generation, however, the clean image is unavailable. The neural network must learn a reverse transition using only the current noisy sample (and timestep, plus optional conditioning information). Do not confuse an analytically tractable forward posterior with the learned reverse distribution.

---

## 4. Multivariate Gaussian distributions

### 4.1 Definition

For a vector \(x\in\mathbb R^D\), a non-degenerate multivariate Gaussian is written:

\[
x\sim\mathcal N(\mu,\Sigma),
\]

where \(\mu\in\mathbb R^D\) is the mean vector and \(\Sigma\in\mathbb R^{D\times D}\) is a symmetric positive-definite covariance matrix. Its density is:

\[
p(x)=\frac{1}{(2\pi)^{D/2}|\Sigma|^{1/2}}
\exp\left[-\frac12(x-\mu)^\top\Sigma^{-1}(x-\mu)\right].
\]

### 4.2 Isotropic Gaussian noise

Diffusion models commonly use an isotropic Gaussian:

\[
\epsilon\sim\mathcal N(0,I).
\]

The covariance is the identity matrix, so each coordinate has variance one and distinct coordinates are uncorrelated. For a tensor, independent scalar Gaussian values are sampled for every batch, channel, row, and column position.

A scaled and shifted Gaussian obeys the affine transformation rule:

\[
X\sim\mathcal N(\mu,\Sigma)
\quad\Longrightarrow\quad
AX+b\sim\mathcal N(A\mu+b,A\Sigma A^\top).
\]

In particular, for scalar \(a,b\):

\[
aX+b\sim\mathcal N(a\mu+b,a^2\sigma^2).
\]

The square on the scale factor is why the coefficient multiplying a Gaussian standard deviation is not itself the variance.

### 4.3 Reparameterized sampling

If \(\epsilon\sim\mathcal N(0,I)\), then:

\[
X=\mu+\sigma\epsilon
\quad\Longrightarrow\quad
X\sim\mathcal N(\mu,\sigma^2 I).
\]

This is a reparameterization: a sample from a parameterized Gaussian is expressed using a parameter-independent standard-normal random variable. In diffusion, it gives a direct way to construct a noisy image from the clean image and a noise sample.

---

## 5. Constructing the forward Markov chain

### 5.1 One-step transition kernel

Choose a variance schedule \(\{\beta_t\}_{t=1}^{T}\), with \(0<\beta_t<1\). Define:

\[
\alpha_t=1-\beta_t.
\]

The forward transition is:

\[
q(x_t\mid x_{t-1})
=\mathcal N\left(x_t;\sqrt{\alpha_t}x_{t-1},\beta_t I\right).
\tag{1}
\]

Using Gaussian reparameterization, sample it as:

\[
x_t=\sqrt{\alpha_t}x_{t-1}+\sqrt{\beta_t}\,z_t,
\qquad z_t\sim\mathcal N(0,I).
\tag{2}
\]

Interpretation:

- \(\sqrt{\alpha_t}\) scales the previous state and retains signal.
- \(\sqrt{\beta_t}\) scales the newly introduced standard Gaussian noise.
- The injected **variance** is \(\beta_t\), not \(\sqrt{\beta_t}\).

The Markov chain is:

\[
q(x_{1:T}\mid x_0)=\prod_{t=1}^{T}q(x_t\mid x_{t-1}).
\tag{3}
\]

### 5.2 What the Markov assumption does—and does not—say

The next noisy state depends on the immediately preceding state, not directly on the full history. This is a property of the designed stochastic process. It does not mean that natural images themselves are Markov chains over time. The chain is an artificial corruption process constructed to make a tractable generative model.

### 5.3 Cumulative signal retention

Define:

\[
\bar\alpha_t=\prod_{s=1}^{t}\alpha_s,
\qquad \bar\alpha_0=1.
\tag{4}
\]

The bar indicates a cumulative product. Since \(0<\alpha_t<1\), the sequence \(\bar\alpha_t\) is non-increasing. It describes how much of the original signal coefficient remains after repeated transitions.

---

## 6. Derivation: closed-form marginal \(q(x_t\mid x_0)\)

This is the central result needed to train a DDPM efficiently.

### 6.1 Expand the first transitions

For the first transition:

\[
x_1=\sqrt{\alpha_1}x_0+\sqrt{\beta_1}z_1.
\]

For the second:

\[
\begin{aligned}
x_2
&=\sqrt{\alpha_2}x_1+\sqrt{\beta_2}z_2\\
&=\sqrt{\alpha_2\alpha_1}x_0
+\sqrt{\alpha_2\beta_1}z_1
+\sqrt{\beta_2}z_2.
\end{aligned}
\]

Continue recursively:

\[
x_t=\sqrt{\bar\alpha_t}x_0+
\sum_{i=1}^{t}\left(\sqrt{\beta_i}\prod_{j=i+1}^{t}\sqrt{\alpha_j}\right)z_i.
\tag{5}
\]

The sum is a linear combination of independent Gaussian random variables, so it is Gaussian.

### 6.2 Derive the covariance

The noise terms are independent and have identity covariance. Therefore, the covariance of their weighted sum is the sum of squared coefficients times \(I\):

\[
\begin{aligned}
\operatorname{Cov}(x_t\mid x_0)
&=\sum_{i=1}^{t}\left(\beta_i\prod_{j=i+1}^{t}\alpha_j\right)I\\
&=\left(1-\prod_{j=1}^{t}\alpha_j\right)I\\
&=(1-\bar\alpha_t)I.
\end{aligned}
\]

The middle equality follows by telescoping, using \(\beta_i=1-\alpha_i\).

The conditional mean from Equation (5) is \(\sqrt{\bar\alpha_t}x_0\). Thus:

\[
\boxed{
q(x_t\mid x_0)=
\mathcal N\left(\sqrt{\bar\alpha_t}x_0,
(1-\bar\alpha_t)I\right)
}
\tag{6}
\]

### 6.3 Direct sampling equation

Using reparameterization, Equation (6) becomes:

\[
\boxed{
x_t=\sqrt{\bar\alpha_t}x_0+
\sqrt{1-\bar\alpha_t}\,\epsilon,
\quad \epsilon\sim\mathcal N(0,I).
}
\tag{7}
\]

This equation lets us sample a noisy image at any selected timestep directly. We do **not** need to execute every preceding transition. This is especially important during training: sample a clean image, sample a timestep, sample Gaussian noise, and construct \(x_t\) in one operation.

### 6.4 Boundary checks

At the clean-state convention \(t=0\), \(\bar\alpha_0=1\), giving:

\[
q(x_0\mid x_0)=\mathcal N(x_0,0\cdot I),
\]

which is a degenerate distribution concentrated at the clean sample. After many transitions, a useful schedule makes \(\bar\alpha_T\) small, so the noisy state is dominated by Gaussian noise. It is usually small rather than mathematically exactly zero.

---

## 7. Derivation: exact forward posterior \(q(x_{t-1}\mid x_t,x_0)\)

This posterior is useful for understanding the reverse transition and deriving DDPM training objectives.

### 7.1 The two distributions to combine

From the forward transition:

\[
q(x_t\mid x_{t-1})=
\mathcal N(\sqrt{\alpha_t}x_{t-1},\beta_t I).
\]

From the closed-form marginal at the preceding timestep:

\[
q(x_{t-1}\mid x_0)=
\mathcal N(\sqrt{\bar\alpha_{t-1}}x_0,
(1-\bar\alpha_{t-1})I).
\]

By Bayes' rule, treating the second as the prior over \(x_{t-1}\) and the first as the likelihood of \(x_t\):

\[
q(x_{t-1}\mid x_t,x_0)
\propto q(x_t\mid x_{t-1})q(x_{t-1}\mid x_0).
\]

The product of two Gaussian factors in \(x_{t-1}\) is Gaussian.

### 7.2 Posterior variance

For a scalar coordinate, the prior variance is \(1-\bar\alpha_{t-1}\), and the likelihood variance after accounting for the coefficient \(\sqrt{\alpha_t}\) contributes precision \(\alpha_t/\beta_t\). The posterior precision is:

\[
\frac{1}{\tilde\beta_t}
=\frac{1}{1-\bar\alpha_{t-1}}+\frac{\alpha_t}{\beta_t}.
\]

Combining the fractions and using \(\bar\alpha_t=\alpha_t\bar\alpha_{t-1}\):

\[
\boxed{
\tilde\beta_t=\beta_t
\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}.
}
\tag{8}
\]

### 7.3 Posterior mean

Completing the square gives:

\[
\boxed{
\tilde\mu_t(x_t,x_0)=
\frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}
{1-\bar\alpha_t}x_0
+
\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}
{1-\bar\alpha_t}x_t.
}
\tag{9}
\]

Therefore:

\[
\boxed{
q(x_{t-1}\mid x_t,x_0)=
\mathcal N\left(\tilde\mu_t(x_t,x_0),
\tilde\beta_t I\right).
}
\tag{10}
\]

### 7.4 Boundary at the first transition

For mathematical transition \(t=1\), \(\bar\alpha_0=1\), so \(\tilde\beta_1=0\) and the posterior mean reduces to \(x_0\). In code, this corresponds to scheduler array index `t=0`. A zero posterior variance at this boundary is expected; it is not a numerical bug. When a log variance is needed, implementations commonly clamp the variance before taking its logarithm.

### 7.5 Why the learned reverse model is different

The analytic posterior in Equation (10) depends on the clean image \(x_0\). At generation time, we only possess a noisy sample \(x_t\). The learned model instead parameterizes a reverse transition such as:

\[
p_\theta(x_{t-1}\mid x_t)
=\mathcal N(\mu_\theta(x_t,t),\Sigma_\theta(x_t,t)).
\]

The neural network is trained so that its reverse process approximates the true reverse dynamics. The exact posterior above provides a mathematical target for deriving and understanding that training problem.

---

## 8. Noise schedules

A schedule determines how much variance is added at each transition. It is not a cosmetic hyperparameter: it changes the distribution of noisy inputs seen during training and therefore changes the denoising task.

### 8.1 Linear schedule

The conventional linear schedule is:

\[
\beta_t=\operatorname{linspace}(\beta_{\min},\beta_{\max},T).
\tag{11}
\]

A commonly used 1,000-step example sets \(\beta_{\min}=10^{-4}\) and \(\beta_{\max}=0.02\). This is a baseline, not a universal optimum. When changing the number of timesteps or dataset resolution, schedule behavior should be inspected rather than assumed to transfer unchanged.

### 8.2 Cosine schedule

Nichol and Dhariwal proposed defining the cumulative signal-retention curve first:

\[
f(t)=\cos^2\left(
\frac{t/T+s}{1+s}\frac{\pi}{2}
\right),
\]

\[
\bar\alpha_t=\frac{f(t)}{f(0)}.
\tag{12}
\]

Convert this to transition variances by:

\[
\beta_t=1-\frac{\bar\alpha_t}{\bar\alpha_{t-1}}.
\tag{13}
\]

In practice, cap \(\beta_t\) (often at 0.999) to avoid a singular endpoint. The paper uses a small offset \(s=0.008\). The motivation is to shape the cumulative signal decay more gradually near the endpoints and avoid unnecessarily destroying information too early for the image resolutions studied in that work.

### 8.3 Compare the schedules using cumulative signal retention

Do not compare schedules by looking only at \(\beta_t\). Also inspect:

- \(\bar\alpha_t\): cumulative retained signal coefficient squared.
- \(1-\bar\alpha_t\): cumulative noise variance under the normalized isotropic construction.
- \(\operatorname{SNR}(t)=\bar\alpha_t/(1-\bar\alpha_t)\): nominal coefficient-level signal-to-noise ratio.

The SNR expression describes the ratio of the signal coefficient squared to the injected noise variance. Its interpretation as an empirical image SNR assumes a compatible data scaling and variance convention; it is not a measurement of semantic information.

### 8.4 Schedule design is an empirical research question

A schedule should be assessed with the same data pipeline, model, optimizer, compute budget, and evaluation protocol. Otherwise, observed differences may be confounded. The cosine schedule is an important published alternative, but this lesson does not claim it is always superior on every dataset or model size.

---

## 9. Numerical implementation considerations

1. **Keep scheduler coefficients in FP32 initially.** Mixed precision may be used for model operations later, but schedule construction and sensitive scalar coefficients should be checked carefully.
2. **Use `torch.cumprod` for \(\bar\alpha_t\).** It computes the cumulative product along the chosen dimension.
3. **Use integer timestep tensors.** For a batch, `t` should have shape `[B]` and dtype `torch.long`.
4. **Broadcast coefficients across image dimensions.** A coefficient selected per batch item should reshape to `[B, 1, 1, 1]` for an image batch.
5. **Validate timestep range.** Valid code indices are `[0, T-1]`.
6. **Preserve device consistency.** Images, noise, timesteps, and extracted coefficients must be on compatible devices.
7. **Do not silently repair invalid schedules.** Validate the input range and report invalid configurations.
8. **Clamp only where mathematically justified.** For example, a log posterior variance requires a positive numerical floor; this does not change the theoretical zero variance at the first transition.
9. **Seed experiments, not every training operation.** A fixed seed is useful for reproducible demonstrations and unit tests. Full training reproducibility may require controlling additional nondeterministic GPU operations.

---

## 10. Practical implementation

### 10.1 Environment

Use the project Python 3.11 environment. Install a CUDA-enabled PyTorch build using the official PyTorch installation selector for your Windows/CUDA configuration. Do not blindly install a CUDA wheel that does not match the current supported installation command.

Then install the remaining requirements:

```powershell
python -m pip install -r requirements.txt
```

### 10.2 Experiment A — Gaussian diagnostics

Run:

```powershell
python code/gaussian_process.py --samples 100000 --seed 42
```

Observe the empirical mean and standard deviation. For a sufficiently large sample, they should be close to 0 and 1, respectively. Sampling error means they will not be exactly equal.

### 10.3 Experiment B — Compare linear and cosine schedules

Run:

```powershell
python code/compare_schedules.py --timesteps 1000 --output outputs/schedule_comparison.png --summary-output outputs/schedule_summary.csv
```

Inspect all three panels: transition variance \(\beta_t\), cumulative signal retention \(\bar\alpha_t\), and nominal SNR. Explain where the schedules differ most and why comparing only beta values is incomplete.

### 10.4 Experiment C — Visualize forward diffusion on CIFAR-10

Run:

```powershell
python code/diffusion_experiment.py --timesteps 1000 --schedule linear --image-index 0 --output outputs/forward_diffusion_linear.png
```

Then repeat with:

```powershell
python code/diffusion_experiment.py --timesteps 1000 --schedule cosine --image-index 0 --output outputs/forward_diffusion_cosine.png
```

The script downloads CIFAR-10 through `torchvision` on the first run if it is not already present. A network connection is required for that initial download. The experiment visualizes the same clean sample at selected noising levels. It does not train a generative model.

### 10.5 Experiment D — Unit tests

Run:

```powershell
python -m unittest discover -s tests -v
```

All tests should pass before this scheduler is reused in later lessons.

---

## 11. Expected results and interpretation

### 11.1 Gaussian diagnostics

With a large number of samples, empirical mean should be near zero and empirical standard deviation near one. Small deviations are expected due to finite-sample variation.

### 11.2 Schedule plots

- Both schedules should have positive beta values below one.
- Their cumulative alpha products should be non-increasing.
- Their nominal SNR should decrease over time.
- Linear and cosine schedules should not have identical curves.

### 11.3 Forward diffusion grid

The first code timestep (index 0) should be visually close to the clean image, although a small amount of noise has already been applied. Later timesteps should become progressively less recognizable. The final timestep should be dominated by noise for the configured schedule.

### 11.4 What this lesson does not establish

A correct forward noising process does not prove that a learned reverse model will generate good images. Image quality depends on model capacity, optimization, data, objective, schedule, sampler, compute, and evaluation. Training and evaluating the reverse model are later milestones.

---

## 12. Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| `torch.cuda.is_available()` is false | CPU-only PyTorch build, incompatible driver/runtime, or unavailable GPU | Check NVIDIA driver and install the appropriate PyTorch CUDA build using the official selector |
| `torchvision` import fails | Version mismatch between PyTorch and torchvision | Install a compatible pair from the official PyTorch selector |
| CIFAR-10 download fails | Network, proxy, or certificate issue | Retry on a permitted network or manually place the official dataset in the expected root |
| `IndexError` for timestep | Index is outside `[0, T-1]` | Check the zero-based code convention |
| Device mismatch error | Scheduler tensors and image batch are on different devices | Move the scheduler with `.to(device)` or run the image on the scheduler's device |
| NaN in log variance | Zero posterior variance at first transition | Use the provided clipped log-variance utility; retain exact zero for the mathematical variance |
| The last image is not pure static | Finite terminal signal retention and schedule choice | Inspect final \(\bar\alpha_T\); do not assume it is exactly zero |
| Empirical noise mean is not exactly zero | Finite sample size | Increase sample count; compare against statistical tolerance |

---

## 13. Research assignments

### Assignment 1 — Derivation

Starting from Equation (2), independently derive Equation (6). Your derivation must show both the conditional mean and covariance. Do not quote the final formula without showing the telescoping covariance sum.

### Assignment 2 — Posterior derivation

Derive Equations (8) and (9) by multiplying the Gaussian likelihood and Gaussian prior and completing the square. State the prior precision and likelihood precision explicitly.

### Assignment 3 — Schedule comparison

For `T=1000`, plot linear and cosine schedules. Record:

- \(\beta_1\), \(\beta_T\)
- \(\bar\alpha_T\)
- nominal SNR at code indices 0, 99, 499, and 999
- the timestep at which \(\bar\alpha_t\) first falls below 0.5

Explain why these numbers alone do not establish which schedule yields better generated images.

### Assignment 4 — Resolution and schedule sensitivity

Read the noise-schedule discussion in Nichol and Dhariwal (2021). Summarize why the linear schedule used in the original DDPM work was described as suboptimal for some lower-resolution experiments in the improved-DDPM study. Identify which parts of that observation are tied to their experimental setup.

### Assignment 5 — Code audit

Inspect `code/noise_scheduler.py` and answer:

1. Why is `alphas_cumprod_prev` prefixed with one?
2. Why is the posterior variance at code index 0 equal to zero?
3. Why is the log variance clamped while the posterior variance is not altered in the returned exact value?
4. Why does `q_sample` accept externally supplied noise?
5. What tests would you add before using this scheduler in a full training loop?

---

## 14. Knowledge check

Answer without looking at the notes first.

1. State the first-order Markov factorization of the forward chain.
2. Define \(\alpha_t\) and \(\bar\alpha_t\).
3. Explain why the variance of \(aX\) is \(a^2\operatorname{Var}(X)\).
4. Write the closed-form distribution \(q(x_t\mid x_0)\).
5. Why can we sample \(x_t\) without simulating all previous states?
6. Write the exact forward posterior variance.
7. What does a low value of \(\bar\alpha_t\) indicate?
8. Why does the code's first timestep correspond to paper timestep one?
9. What is nominal SNR in a DDPM schedule?
10. Why must schedule comparisons control other experimental variables?

---

## 15. Research log template

Copy this block into `research/research_logs/` for each experiment.

```markdown
# Experiment: [ID and title]

- Date:
- Researcher:
- Git commit:
- Python / PyTorch / torchvision versions:
- GPU / driver:
- Dataset and preprocessing:
- Schedule and timestep count:
- Random seed:

## Hypothesis

## Controlled variables

## Independent variable

## Method

## Results

## Figures and artifact paths

## Interpretation

## Limitations / possible confounders

## Next experiment
```

---

## 16. Lesson completion criteria

Mark Lesson 02 complete only when all of the following are true:

- [ ] You can explain joint, marginal, and conditional distributions.
- [ ] You can explain why the forward process is Markovian.
- [ ] You can derive the closed-form marginal \(q(x_t\mid x_0)\).
- [ ] You can derive the posterior mean and variance.
- [ ] You understand the zero-based code timestep convention.
- [ ] Both schedule curves have been generated and inspected.
- [ ] CIFAR-10 forward diffusion has been visualized for both schedules.
- [ ] All unit tests pass.
- [ ] At least one research log has been completed.

---

## 17. Next lesson

### Lesson 03 — Diffusion Objectives and Noise Prediction

Planned topics:

1. Latent-variable generative modelling and the DDPM variational objective.
2. Reverse-process parameterization.
3. Derivation of the simplified noise-prediction objective.
4. Why the network receives both \(x_t\) and timestep \(t\).
5. Mean prediction versus noise prediction.
6. MSE loss and its limitations.
7. Training-time timestep sampling.
8. Implementing and testing the noise-prediction loss.

**Next milestone:** connect the mathematical forward process to a learnable denoising objective. We will not build the U-Net until the objective and its inputs are clear.

---

## 18. References

1. Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models*. Advances in Neural Information Processing Systems. arXiv:2006.11239. https://arxiv.org/abs/2006.11239
2. Nichol, A. Q., & Dhariwal, P. (2021). *Improved Denoising Diffusion Probabilistic Models*. Proceedings of the 38th International Conference on Machine Learning, PMLR 139, 8162–8171. https://proceedings.mlr.press/v139/nichol21a.html
3. Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., & Poole, B. (2021). *Score-Based Generative Modeling through Stochastic Differential Equations*. International Conference on Learning Representations. https://arxiv.org/abs/2011.13456
4. PyTorch documentation. `torch.randn_like`. https://docs.pytorch.org/docs/stable/generated/torch.randn_like.html
5. PyTorch documentation. `torch.cumprod`. https://docs.pytorch.org/docs/stable/generated/torch.cumprod.html
6. PyTorch documentation. `torch.gather`. https://docs.pytorch.org/docs/stable/generated/torch.gather.html

### Suggested reading order

- First: Ho et al. (2020), Sections 2–3.
- Second: Nichol and Dhariwal (2021), especially the noise-schedule discussion.
- Third: Song et al. (2021), for the continuous-time connection after the discrete DDPM foundation is secure.

---

**End of Lesson 02 — IMAGEGEN-AI Research Curriculum**

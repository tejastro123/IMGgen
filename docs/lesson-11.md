# IMAGEGEN-AI — Lesson 11

## Classifier-Free Guidance: Theory, Guidance Rescaling, and Controlled Evaluation

**Project:** IMAGEGEN-D1 / IMAGEGEN-D1-CC  
**Phase:** Conditional diffusion and inference research  
**Level:** Advanced undergraduate / early graduate research engineering  
**Framework:** PyTorch  
**Dataset:** CIFAR-10, 32 × 32 RGB  
**Code status:** Source files and run instructions are supplied. Code was not executed or tested during preparation, as requested.

---

## 1. Lesson overview

Lesson 10 introduced class-conditional diffusion for CIFAR-10. Its `ClassConditionedDiffusionUNet` extends the Lesson 07 U-Net with a learned class embedding. Its training loop randomly replaces some class labels with a null-class token, and its DDIM sampler combines conditional and unconditional noise estimates.

This lesson turns that foundation into a controlled research study of **classifier-free guidance (CFG)**. It formalizes the guidance equation, establishes an explicit scale convention, introduces an optional prediction-rescaling method, and supplies scripts that compare guidance scales while holding the checkpoint, classes, initial noise, DDIM steps, and stochasticity fixed.

### 1.1 Learning objectives

By the end of this lesson, you should be able to:

1. Explain why the conditional model must also learn a null-condition path.
2. Derive the classifier-free guidance interpolation/extrapolation rule.
3. Distinguish the Lesson 10 scale convention from alternate paper/library conventions.
4. Explain how guidance changes the trade-off between condition adherence, fidelity, and diversity.
5. Implement sequential and concatenated conditional/unconditional model evaluations.
6. Explain the purpose and limitations of guidance rescaling.
7. Design a paired guidance-scale sweep with fixed starting noise.
8. Report CFG experiments with sufficient configuration details for reproduction.

### 1.2 Prerequisites and required project folders

- IMAGEGEN-AI Lesson 07: U-Net and `DDPMSchedule` implementation.
- IMAGEGEN-AI Lesson 10: `ClassConditionedDiffusionUNet`, condition-dropout training script, and class-conditional checkpoint.
- Python 3.11 and a CUDA-compatible PyTorch/torchvision installation for GPU execution.
- Familiarity with the DDIM update from Lesson 09 and the Lesson 10 class-label/null-label convention.

**Checkpoint requirement:** CFG sampling requires a class-conditional checkpoint produced by Lesson 10. A standalone unconditional Lesson 07 checkpoint is not enough. It can initialize the shared U-Net weights, but the class embedding and null-condition behaviour must be trained on labeled data.

---

## 2. Classifier-free guidance: probabilistic interpretation

### 2.1 Conditional and unconditional scores

A class-conditional diffusion model approximates a conditional distribution:

\[
 p_\theta(x\mid y),
\]

where \(y\) is a class label. The same model is also trained to handle a null condition, providing an approximation to the unconditional distribution:

\[
 p_\theta(x).
\]

For a noisy state \(x_t\) and timestep \(t\), the denoiser predicts noise under either condition:

\[
 \epsilon_c=\epsilon_\theta(x_t,t,y),
 \qquad
 \epsilon_u=\epsilon_\theta(x_t,t,\varnothing).
\]

Here, the subscript \(c\) means conditional and \(u\) means unconditional/null-conditioned.

CFG combines these predictions at inference. It does not train a second network or require an external classifier. The same parameterized model is evaluated with two different condition inputs. This is the central idea of Ho and Salimans (2022).

### 2.2 Why condition dropout is required

During Lesson 10 training, the label is replaced by the null-class index with probability \(p_{\mathrm{drop}}\):

\[
 \tilde y=\begin{cases}
 \varnothing,&\text{with probability }p_{\mathrm{drop}},\\
 y,&\text{otherwise.}
 \end{cases}
\]

The denoiser therefore learns both:

\[
 \epsilon_\theta(x_t,t,y)\approx\epsilon,
 \qquad
 \epsilon_\theta(x_t,t,\varnothing)\approx\epsilon.
\]

For CIFAR-10, Lesson 10 reserves class index 10 as the null token; valid semantic labels remain 0 through 9. The Lesson 10 configuration uses `class_drop_probability: 0.1` as its starting experiment setting.

If the model was trained only with valid labels and never saw the null token, its null-conditioned prediction is out-of-distribution. CFG should not be enabled on such a checkpoint without an appropriate training procedure.

---

## 3. Guidance equation and scale conventions

### 3.1 The convention used by IMAGEGEN-D1

Lesson 10 implements:

\[
 \boxed{\epsilon_{\mathrm{cfg}}
 =\epsilon_u+s(\epsilon_c-\epsilon_u)}
\]

where \(s\) is the `guidance_scale` argument.

The scale has the following interpretation:

| Scale \(s\) | Result | Interpretation |
|---:|---|---|
| 0 | \(\epsilon_u\) | Unconditional prediction |
| 1 | \(\epsilon_c\) | Conditional prediction, no extrapolation |
| Between 0 and 1 | Convex combination | Between unconditional and conditional estimates |
| Greater than 1 | Extrapolation | Stronger push toward the condition |

The identity at \(s=1\) follows directly:

\[
 \epsilon_u+1(\epsilon_c-\epsilon_u)=\epsilon_c.
\]

At \(s>1\), the conditional direction is extrapolated beyond the conditional prediction. This can improve class adherence, but stronger guidance is not guaranteed to improve every aspect of image quality.

### 3.2 Avoiding a common scale-convention error

Some papers and libraries write an equivalent-looking expression with a different parameterization, for example:

\[
 \epsilon_{\mathrm{cfg}}
 =\epsilon_c+w(\epsilon_c-\epsilon_u).
\]

Under that expression, \(w=0\) is the conditional prediction. It is related to the Lesson 10 parameter by:

\[
 s=1+w.
\]

Other formulations write:

\[
 \epsilon_{\mathrm{cfg}}
 =w\epsilon_c+(1-w)\epsilon_u,
\]

where \(w=1\) is conditional and values above one extrapolate. This is algebraically the same as the Lesson 10 convention with \(s=w\).

**Implementation rule:** Always report the exact equation and scale convention with a result. Do not compare a numeric guidance value across codebases until their conventions are checked.

### 3.3 Why CFG changes sample behaviour

The conditional-minus-unconditional vector

\[
 \Delta\epsilon=\epsilon_c-\epsilon_u
\]

is the model's estimated change in prediction associated with providing the condition. CFG adds a scaled amount of this direction to the unconditional prediction:

\[
 \epsilon_{\mathrm{cfg}}=\epsilon_u+s\Delta\epsilon.
\]

Increasing \(s\) can make the requested class more influential. At the same time, aggressive extrapolation can move predictions away from the model's typical training-time prediction range. Possible consequences include oversaturated colours, repeated textures, brittle details, reduced sample diversity, or unstable denoising trajectories.

These are hypotheses to evaluate, not guaranteed outcomes at every scale or on every model.

---

## 4. Guidance prediction implementation

### 4.1 Sequential inference

The memory-conservative procedure performs two forward passes:

1. Evaluate the model with the null-class labels.
2. Evaluate the model with the requested class labels.
3. Combine the two epsilon predictions.

Pseudocode:

```text
null_labels = fill(batch_size, num_classes)
eps_uncond = model(x_t, t, null_labels)
eps_cond   = model(x_t, t, labels)
eps_cfg    = eps_uncond + scale * (eps_cond - eps_uncond)
```

This is the default in Lesson 11 and is recommended for a 6 GB GPU because each model forward sees the original batch size.

### 4.2 Concatenated inference

An alternative duplicates the noisy images and timesteps, then evaluates both conditions in one larger model call:

```text
x_pair       = concatenate([x_t, x_t])
t_pair       = concatenate([t, t])
y_pair       = concatenate([null_labels, labels])
predictions  = model(x_pair, t_pair, y_pair)
eps_uncond, eps_cond = split(predictions)
```

The effective forward batch doubles. This can reduce Python/kernel-launch overhead on some systems, but it increases activation memory and can cause out-of-memory errors. Compare it only after the sequential version works.

### 4.3 Guidance in the DDIM trajectory

At a selected denoising timestep, first calculate \(\epsilon_{\mathrm{cfg}}\). Estimate the clean image:

\[
 \hat x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\epsilon_{\mathrm{cfg}}}
 {\sqrt{\bar\alpha_t}}.
\]

For the next selected timestep \(t' < t\), define:

\[
 \sigma_t^2=\eta^2
 \frac{1-\bar\alpha_{t'}}{1-\bar\alpha_t}
 \left(1-\frac{\bar\alpha_t}{\bar\alpha_{t'}}\right).
\]

Then:

\[
 x_{t'}=\sqrt{\bar\alpha_{t'}}\hat x_0+
 \sqrt{1-\bar\alpha_{t'}-\sigma_t^2}\epsilon_{\mathrm{cfg}}
 +\sigma_t z,
 \qquad z\sim\mathcal N(0,I).
\]

The primary controlled CFG experiment uses \(\eta=0\), making the DDIM trajectory deterministic given the checkpoint, class labels, initial noise, guidance settings, and timestep sequence. This isolates the effect of changing the guidance scale.

---

## 5. Guidance rescaling

### 5.1 Motivation

A high guidance scale can increase the magnitude or standard deviation of the guided prediction. One practical correction compares the per-sample standard deviation of the guided prediction with that of the conditional prediction.

For each sample, calculate standard deviations across channel and spatial dimensions:

\[
 \sigma_{\mathrm{cfg}}=\operatorname{Std}(\epsilon_{\mathrm{cfg}}),
 \qquad
 \sigma_c=\operatorname{Std}(\epsilon_c).
\]

Construct a standard-deviation-adjusted prediction:

\[
 \epsilon_{\mathrm{rescaled}}=
 \epsilon_{\mathrm{cfg}}\frac{\sigma_c}{\sigma_{\mathrm{cfg}}+\varepsilon}.
\]

Blend it with the original guided prediction:

\[
 \boxed{\epsilon_{\mathrm{final}}=
 r\epsilon_{\mathrm{rescaled}}+(1-r)\epsilon_{\mathrm{cfg}}}
\]

where \(r\in[0,1]\) is `guidance_rescale`.

- \(r=0\): do not rescale.
- \(r=1\): use the fully standard-deviation-adjusted prediction.
- Intermediate values: blend the two predictions.

The Lesson 11 implementation calculates the standard deviation independently for each batch element, over all non-batch dimensions.

### 5.2 What guidance rescaling is not

Guidance rescaling is not:

- classifier-free condition dropout;
- dynamic thresholding of \(\hat x_0\);
- clipping the final image to \([-1,1]\);
- a substitute for training a proper null-condition path.

It is an inference-time adjustment to the guided prediction. Its benefit depends on the model, dataset, sampler, and guidance scale. The first experiment should set `guidance_rescale: 0.0`; introduce rescaling only as a separate ablation.

---

## 6. Controlled experimental design

### 6.1 Research question

How does the CFG scale affect class adherence and visual quality for the same class-conditional IMAGEGEN-D1 checkpoint?

### 6.2 Paired comparison protocol

For every scale in the sweep, hold these variables fixed:

- model checkpoint and selected weight set (online or EMA);
- class labels and ordering;
- initial Gaussian noise tensor;
- DDIM inference timestep sequence and number of steps;
- eta (use 0 for the primary experiment);
- image clipping behaviour;
- batch partitioning and precision mode.

Only the guidance scale should change in the primary sweep.

The script `cfg_scale_sweep.py` creates one initial-noise tensor and reuses it for every scale. This makes per-class, per-seed visual comparisons paired rather than relying on different random starting points.

### 6.3 Suggested initial scale sweep

Use:

\[
 s\in\{0,0.5,1,1.5,2,3,5\}.
\]

This set includes the unconditional endpoint, the conditional endpoint, moderate extrapolation, and stronger extrapolation. It is an exploratory grid, not a prescribed optimum.

Start with:

- `weights: ema`;
- `steps: 50`;
- `eta: 0.0`;
- `guidance_rescale: 0.0`;
- `batch_mode: sequential`;
- `batch_size: 2`;
- fixed seed `1234`.

Repeat promising comparisons with additional seeds. A single 10-image class grid is not enough to claim a robust improvement in diversity or fidelity.

### 6.4 Online versus EMA is a separate comparison

Do not mix the weight-set comparison into the first guidance-scale experiment. First select one checkpoint and one weight set, then sweep guidance. Afterward, repeat the same controlled setup with the other weight set.

Report the exact checkpoint step and whether `online` or `ema` weights were used. EMA and online weights represent distinct parameter states.

---

## 7. Classifier-free training ablation

Lesson 10 already implements condition dropout in `train_class_conditional.py`. This lesson supplies three small configuration fragments for a controlled follow-up study:

- `dropout_ablation_005.yaml`: class-drop probability 0.05;
- `dropout_ablation_010.yaml`: class-drop probability 0.10;
- `dropout_ablation_020.yaml`: class-drop probability 0.20.

These are **override fragments**, not standalone full training configurations. For each run, copy the complete Lesson 10 `class_conditional_cifar10.yaml` configuration, change only `training.class_drop_probability`, and use a distinct output directory. Keep architecture, data order/seed policy, optimizer, learning-rate schedule, number of optimizer steps, and checkpoint selection consistent.

This ablation asks whether changing the frequency of null-condition training examples affects the conditional/unconditional prediction trade-off. A higher dropout rate gives the null-condition path more training examples but reduces the share of conditional examples. The best setting must be determined empirically.

Do not initialize each ablation from a different, already diverged conditional checkpoint unless that is the specific experimental variable. Record initialization and training steps for every run.

---

## 8. Code package map

| Path | Responsibility |
|---|---|
| `src/imagegen_lesson11/guidance.py` | CFG combination, prediction rescaling, sequential/concatenated forward modes |
| `src/imagegen_lesson11/sampling.py` | DDIM sampling with CFG |
| `scripts/_common.py` | Source-path setup, checkpoint loading, chunking, fixed noise, image saving |
| `scripts/sample_cfg.py` | Generate a class grid at one guidance scale |
| `scripts/cfg_scale_sweep.py` | Paired guidance-scale sweep with shared initial noise |
| `configs/cfg_cifar10.yaml` | Sampling protocol and experiment defaults |
| `configs/dropout_ablation_*.yaml` | Condition-dropout override fragments for Lesson 10 training |
| `tests/test_guidance.py` | Algebra and rescaling unit-test source |
| `tests/test_sampling_integration.py` | Optional Lesson 07/Lesson 10 integration-test source |
| `docs/experiment_log_template.md` | Reproducible experiment record |

The scripts load the class-conditioned architecture from Lesson 10 and the diffusion schedule from Lesson 07. They do not modify either earlier project folder.

---

## 9. Execution instructions

Follow `README.md` for complete Windows PowerShell commands.

### 9.1 One-scale generation

```powershell
python scripts/sample_cfg.py `
  --lesson07-root "C:\AI\IMAGEGEN-AI-Lesson-07" `
  --lesson10-root "C:\AI\IMAGEGEN-AI-Lesson-10" `
  --checkpoint "C:\AI\IMAGEGEN-AI-Lesson-10\outputs\cifar10_class_conditional\checkpoint_last.pt" `
  --weights ema `
  --classes 0 1 2 3 4 5 6 7 8 9 `
  --steps 50 --eta 0.0 --guidance-scale 2.0 `
  --guidance-rescale 0.0 --batch-mode sequential `
  --batch-size 2 --seed 1234 --device cuda `
  --output outputs\cfg_scale_2.png
```

### 9.2 Paired scale sweep

```powershell
python scripts/cfg_scale_sweep.py `
  --lesson07-root "C:\AI\IMAGEGEN-AI-Lesson-07" `
  --lesson10-root "C:\AI\IMAGEGEN-AI-Lesson-10" `
  --checkpoint "C:\AI\IMAGEGEN-AI-Lesson-10\outputs\cifar10_class_conditional\checkpoint_last.pt" `
  --weights ema --classes 0 1 2 3 4 5 6 7 8 9 `
  --scales 0 0.5 1 1.5 2 3 5 `
  --steps 50 --eta 0.0 --guidance-rescale 0.0 `
  --batch-mode sequential --batch-size 2 --seed 1234 `
  --device cuda --output-dir outputs\cfg_scale_sweep
```

For a 6 GB GPU, begin with sequential mode and micro-batches of 1 or 2. Concatenated mode doubles the model input batch for the paired predictions and may need more memory.

### 9.3 Optional tests

The test files are provided as source. Set the project paths and run them according to the README. The integration test is skipped unless the Lesson 07 and Lesson 10 roots are supplied.

---

## 10. Research reporting checklist

For each run, record:

1. checkpoint path, checkpoint step, online/EMA selection;
2. exact CFG equation and scale convention;
3. class list, number of samples per class, and seed(s);
4. DDIM inference steps, selected timestep sequence, and eta;
5. guidance-rescale value;
6. sequential or concatenated inference mode;
7. runtime and peak GPU memory if measured;
8. visual observations of class adherence, sample fidelity, diversity, and artifacts;
9. limitations and any deviations from the paired protocol.

Separate visual observations from quantitative metric claims. Do not claim that a scale improves FID, precision, or recall unless those metrics were computed using the same feature extractor, sample count, real-data split, and evaluation protocol.

---

## 11. Research questions and assignments

### Questions

1. Why does CFG require the model to learn a null-condition prediction?
2. Under the Lesson 10 convention, why does scale 1 reproduce the conditional prediction?
3. What is the distinction between interpolation and extrapolation in the CFG equation?
4. Why can a larger guidance scale reduce sample diversity or introduce artifacts?
5. Why must initial noise be held fixed during a guidance-scale comparison?
6. What is the memory/performance trade-off between sequential and concatenated model evaluation?
7. How is guidance rescaling different from dynamic thresholding?
8. What experimental controls are required to compare two condition-dropout probabilities?

### Implementation assignments

- Generate one 10-class grid at scale 1.0.
- Generate a paired sweep at scales 0, 0.5, 1, 1.5, 2, 3, and 5.
- Repeat the sweep with at least three seeds.
- Compare EMA and online in separate sweeps.
- Run a separate rescale ablation with `guidance_rescale` 0.2 or 0.3.
- Fill in `docs/experiment_log_template.md`.

### Research interpretation

Identify the scale range that appears to improve class adherence without unacceptable quality degradation. State the evidence and limitations. Avoid selecting a scale using a single attractive sample.

---

## 12. References

1. Jonathan Ho and Tim Salimans. **Classifier-Free Diffusion Guidance.** arXiv:2207.12598, 2022. https://arxiv.org/abs/2207.12598
2. Chitwan Saharia et al. **Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding (Imagen).** NeurIPS 2022. https://imagen.research.google/paper
3. Lin et al. **Common Diffusion Noise Schedules and Sample Steps are Flawed.** 2023. https://arxiv.org/abs/2305.08891
4. Sadat et al. **Eliminating Oversaturation and Artifacts of High Guidance Scales in Diffusion Models.** ICLR 2025. https://arxiv.org/abs/2410.02416
5. Lesson 10 project source: `imagegen_lesson10/conditioning.py`, `imagegen_lesson10/sampling.py`, and `scripts/train_class_conditional.py`.

---

## 13. Next lesson

**Lesson 12 — Class-Conditional Evaluation and Research Ablations**

The next stage will evaluate class adherence, per-class sample quality, online-versus-EMA checkpoints, condition-dropout ablations, and paired FID/precision/recall protocols. The goal is to establish an evidence-based conditional-generation baseline before attempting larger architectural changes.

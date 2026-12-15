# IMAGEGEN-AI — Lesson 04

## Neural Networks for Diffusion Models: A Timestep-Conditioned Noise Predictor

**Curriculum:** Phase 01 — Foundations of diffusion modelling  
**Lesson:** 04  
**Level:** Advanced undergraduate / early graduate research engineering  
**Primary framework:** PyTorch  
**Target experiment:** CIFAR-10-shaped RGB tensors at 32 × 32  
**Hardware target:** NVIDIA RTX 4050 Laptop GPU, 6 GB VRAM  
**Implementation status:** Reference code and automated tests included

---

## 0. Lesson contract

This lesson builds the first neural network in IMAGEGEN-AI. Given a noisy image and its diffusion timestep, the network predicts the Gaussian noise that was added to the clean image.

The central function is

\[
\epsilon_\theta : (x_t,t) \mapsto \widehat\epsilon.
\]

For an RGB input batch of shape \([B,3,32,32]\), the output must also have shape \([B,3,32,32]\). The network is therefore a dense, per-pixel regression model whose learned features are spatially organized by convolution.

### Important scope boundary

The model implemented here is a **compact, constant-resolution residual CNN**. It is deliberately not the final U-Net architecture. The purpose is to make each building block visible and testable before adding encoder–decoder scales, skip concatenations, attention, and deeper bottlenecks in later lessons.

The architecture is an educational research baseline inspired by common diffusion-model design motifs. It is **not claimed to be an exact reproduction** of the architecture or hyperparameters used in Ho, Jain, and Abbeel (2020).

### Deliverables

By the end of this lesson, the package should provide:

1. A sinusoidal timestep embedding.
2. A learned MLP projection of the timestep embedding.
3. A time-conditioned residual convolution block.
4. A complete noise-prediction CNN.
5. A minimal forward-diffusion schedule and epsilon-prediction loss for integration testing.
6. A forward/backward/optimizer smoke test.
7. Automated tests for shapes, timestep sensitivity, and finite gradients.

---

## 1. Learning objectives

After completing the theory, code, and experiments, you should be able to:

- Explain why a diffusion denoiser needs both the noisy image \(x_t\) and timestep \(t\).
- Derive the tensor dimensions of the network's input and output.
- Explain the role of convolutional layers in local spatial feature extraction.
- Explain the purpose of residual connections in optimization.
- Derive and implement sinusoidal timestep embeddings.
- Explain how a scalar timestep embedding is projected and broadcast into feature maps.
- Explain why Group Normalization can be practical for small-batch image-generation experiments.
- Implement a time-conditioned residual block in PyTorch.
- Implement a complete noise-prediction network and connect it to the simplified DDPM objective.
- Test forward shape, timestep conditioning, backpropagation, and an optimizer update.

---

## 2. Prerequisites and notation

### 2.1 Prerequisites

You should be comfortable with:

- PyTorch tensors, modules, and autograd.
- 2D convolutions and channel dimensions.
- The DDPM forward process and the epsilon-prediction objective from Lessons 02–03.
- The distinction between the clean image \(x_0\) and a noisy state \(x_t\).

### 2.2 Notation table

| Symbol | Meaning | Typical shape |
|---|---|---|
| \(B\) | Batch size | scalar |
| \(C\) | Image channels | 3 for RGB |
| \(H,W\) | Image height and width | 32, 32 |
| \(x_0\) | Clean image batch | \([B,C,H,W]\) |
| \(x_t\) | Noisy image batch at time \(t\) | \([B,C,H,W]\) |
| \(t\) | Integer diffusion index | \([B]\) |
| \(\epsilon\) | Sampled standard Gaussian noise | \([B,C,H,W]\) |
| \(\epsilon_\theta(x_t,t)\) | Predicted noise | \([B,C,H,W]\) |
| \(d_t\) | Timestep embedding dimension | scalar |
| \(d_h\) | Hidden time-MLP dimension | scalar |
| \(C_h\) | CNN hidden channel width | scalar |

### 2.3 Index convention: avoid the off-by-one error

In the mathematical paper notation, the clean image is \(x_0\), and noising transitions are indexed by \(t=1,\ldots,T\). In this codebase, arrays use zero-based Python indices:

- `x0` is the clean image and is **not** a scheduler array index.
- code timestep index `0` represents the first noising transition (paper timestep 1).
- code timestep index `T - 1` represents the final noising transition (paper timestep T).

The model receives a zero-based integer index in \([0,T-1]\). This convention is used consistently in the lesson's model and schedule code.

---

## 3. The denoising problem as conditional regression

The forward process produces a noisy observation

\[
x_t = \sqrt{\bar\alpha_t}x_0 +
      \sqrt{1-\bar\alpha_t}\epsilon,
\qquad \epsilon\sim\mathcal N(0,I).
\]

The simple DDPM training objective asks the network to recover the sampled noise:

\[
\mathcal L_{\mathrm{simple}}(\theta)
= \mathbb E_{x_0,t,\epsilon}
\left[
\left\|\epsilon - \epsilon_\theta(x_t,t)\right\|_2^2
\right].
\]

This is a regression problem with two inputs:

1. **The noisy observation** \(x_t\), which contains spatially structured image information mixed with noise.
2. **The timestep** \(t\), which tells the network the corruption level / noise regime it must interpret.

The target is \(\epsilon\), a tensor with exactly the same shape as \(x_t\).

### Why timestep conditioning matters

The same observed noisy tensor should not be interpreted without its noise level. At low noise levels, the denoiser should make relatively local, detail-preserving corrections. At high noise levels, much less original structure remains, so the network must use broader learned image statistics to predict a plausible noise field. The mapping is therefore conditional on the noise level:

\[
\widehat\epsilon = \epsilon_\theta(x_t,t),
\]

not merely \(\epsilon_\theta(x_t)\).

A network that ignores \(t\) is asked to use one function for many corruption distributions. It loses an explicit variable that distinguishes those tasks.

---

## 4. Why convolutional neural networks?

### 4.1 Images have spatial structure

An image is not an unordered list of pixel values. Nearby pixels are related, edges extend across neighborhoods, textures repeat locally, and object parts occupy spatial regions. A convolution uses a local kernel whose weights are shared across spatial positions.

For an input feature map \(X\), a 2D convolution can be written schematically as

\[
Y_{o,i,j}=b_o +
\sum_{c=1}^{C_{\mathrm{in}}}
\sum_{u=1}^{k_h}\sum_{v=1}^{k_w}
W_{o,c,u,v}X_{c,i+u,j+v}.
\]

The same learned kernel is applied at each spatial location. This weight sharing is a useful inductive bias for image data.

### 4.2 Shape preservation

The lesson's convolutions use kernel size 3, stride 1, and padding 1. For an input spatial dimension \(H\), the output dimension is

\[
H_{\mathrm{out}} =
\left\lfloor\frac{H+2p-d(k-1)-1}{s}+1\right\rfloor.
\]

With \(k=3,p=1,d=1,s=1\), this becomes \(H_{\mathrm{out}}=H\). The same holds for width. Therefore, the network can preserve \(32\times32\) resolution from input to output.

### 4.3 Receptive field

A stack of 3 × 3 convolutions increases the receptive field as information passes through layers. With stride 1 and no dilation, each additional 3 × 3 convolution expands the theoretical receptive field by two pixels in each spatial dimension. This compact CNN can combine information over a growing neighborhood, but its constant-resolution design has limited multiscale context compared with an encoder–decoder U-Net.

That limitation is intentional. Later lessons will introduce downsampling and upsampling paths to build larger effective receptive fields more efficiently.

---

## 5. Residual learning

A plain stack of transformations learns a mapping \(F(x)\). A residual block instead adds a shortcut:

\[
y = x + F(x).
\]

If the input and output channel counts differ, a learned projection can align their dimensions:

\[
y = W_s*x + F(x).
\]

Here \(*\) denotes convolution and \(W_s\) is a 1 × 1 convolution when needed.

### 5.1 Why use residual connections?

The shortcut creates a direct information and gradient path. The block can learn a correction to its input rather than needing to reconstruct the entire representation from scratch. Residual connections are not a guarantee of better results in every setting, but they are a well-established design tool for training deeper neural networks.

### 5.2 Block used in this lesson

Let \(h\) be a feature map and \(e_t\) be the learned timestep vector. Our residual block uses:

\[
h_1 = \operatorname{Conv}_1(\operatorname{SiLU}(\operatorname{GN}_1(h))),
\]

\[
b_t = W_t\,\operatorname{SiLU}(e_t),
\]

\[
h_2 = h_1 + b_t[:, :, None, None],
\]

\[
F(h,e_t)=\operatorname{Conv}_2\left(
\operatorname{Dropout}(\operatorname{SiLU}(\operatorname{GN}_2(h_2)))
\right),
\]

\[
y = \operatorname{Shortcut}(h)+F(h,e_t).
\]

The projected vector is reshaped to \([B,C,1,1]\), then broadcast across the feature map's height and width.

---

## 6. Sinusoidal timestep embeddings

### 6.1 Why encode a scalar timestep?

A scalar timestep contains order and scale information, but a neural network can use a richer representation if the scalar is mapped to multiple periodic features. This is analogous to positional encodings used in sequence models. Diffusion networks commonly map the integer timestep to a sinusoidal feature vector and then learn a nonlinear projection of that vector.

### 6.2 Definition

For an even embedding dimension \(d\), define frequencies

\[
\omega_i = \exp\left(-\frac{i\log M}{d/2}\right),
\qquad i=0,\ldots,d/2-1,
\]

where \(M\) is the maximum period constant (10,000 by default).

Then

\[
\operatorname{PE}(t) =
[\sin(t\omega_0),\ldots,\sin(t\omega_{d/2-1}),
 \cos(t\omega_0),\ldots,\cos(t\omega_{d/2-1})].
\]

The implementation supports odd dimensions by appending a zero feature, although even dimensions are the standard choice for this project.

### 6.3 Learned projection

The fixed sinusoidal vector is passed through an MLP:

\[
e_t = W_2\,\operatorname{SiLU}(W_1\operatorname{PE}(t)+b_1)+b_2.
\]

For this baseline:

- sinusoidal dimension: 128
- hidden time dimension: 256
- MLP activation: SiLU

The time embedding is shared by all residual blocks, while each block has its own learned linear projection from the shared time dimension to its channel dimension.

### 6.4 Why not concatenate the timestep as one extra image channel?

A broadcast scalar channel is a possible baseline, but it provides a limited representation and forces the network to learn how to transform the same scalar at every spatial location through the convolutional stack. A multi-frequency embedding followed by learned projections provides a more expressive conditioning pathway and is widely used in diffusion architectures.

---

## 7. Normalization and activation

### 7.1 Group Normalization

Group Normalization divides channels into groups and normalizes within each group for each sample. It does not rely on batch-wide running statistics in the way Batch Normalization does.

This can be convenient when the GPU budget forces small batches. In this lesson, the default is 8 groups when the channel count is divisible by 8. The implementation selects a valid divisor if a different channel count is provided.

### 7.2 SiLU activation

The SiLU activation is

\[
\operatorname{SiLU}(x)=x\,\sigma(x),
\qquad \sigma(x)=\frac{1}{1+e^{-x}}.
\]

It is smooth and is a common choice in diffusion-model convolutional blocks.

### 7.3 Dropout

Dropout is set to zero by default in this initial baseline. It is exposed as a configuration parameter so later experiments can assess whether it helps. Do not assume dropout improves image generation: it must be evaluated empirically.

---

## 8. Complete architecture

### 8.1 Tensor flow

For a CIFAR-10-like batch:

```text
Input noisy image x_t      [B, 3, 32, 32]
             |
             +----------------------------+
             |                            |
             v                            v
       Input Conv 3x3                Integer timestep t [B]
       3 -> 64                             |
             |                            v
             |                    Sinusoidal embedding
             |                         128-D
             |                            |
             |                            v
             |                       Time MLP
             |                       128 -> 256
             |                            |
             +------------+---------------+
                          |
                          v
             Time-conditioned ResBlock 1
                          |
                          v
             Time-conditioned ResBlock 2
                          |
                          v
             Time-conditioned ResBlock 3
                          |
                          v
             Time-conditioned ResBlock 4
                          |
                          v
                  GroupNorm + SiLU
                          |
                          v
                    Output Conv 3x3
                    64 -> 3
                          |
                          v
          Predicted noise epsilon_hat
                    [B, 3, 32, 32]
```

### 8.2 Configuration

| Component | Baseline value |
|---|---:|
| Input channels | 3 |
| Output channels | 3 |
| Base feature channels | 64 |
| Residual blocks | 4 |
| Time embedding dimension | 128 |
| Time MLP hidden dimension | 256 |
| Diffusion indices | 1,000 |
| Convolution kernel | 3 × 3 |
| Normalization | GroupNorm |
| Activation | SiLU |
| Dropout | 0.0 |

### 8.3 Parameter count

The exact number of trainable parameters is printed by `scripts/model_smoke_test.py`. It depends on the selected constructor arguments. Record the output for your environment in your experiment log; do not copy a parameter count from a different configuration.

### 8.4 Design trade-offs

**Advantages**

- Small and easy to inspect.
- Preserves full spatial resolution.
- Time conditioning is explicit and testable.
- Residual blocks provide stable feature paths.
- Feasible for small image experiments and constrained GPU memory.

**Limitations**

- No multiscale encoder–decoder hierarchy.
- No long-range self-attention.
- Constant feature width can be less compute-efficient than multiscale designs.
- It is a noise predictor, not a complete sampling system by itself.
- Successful smoke tests do not establish useful sample quality.

---

## 9. Integrating the model with the DDPM objective

The network output is connected to the Lesson 03 objective:

1. Sample a clean image batch \(x_0\).
2. Sample integer code timesteps \(t\in\{0,\ldots,T-1\}\).
3. Sample standard Gaussian noise \(\epsilon\).
4. Construct \(x_t\) using the closed-form forward process.
5. Evaluate \(\widehat\epsilon=\epsilon_\theta(x_t,t)\).
6. Compute mean squared error between \(\widehat\epsilon\) and \(\epsilon\).
7. Backpropagate and update \(\theta\).

The implementation returns the scalar loss and an auxiliary dictionary containing `x_t`, `noise`, `predicted_noise`, and `timesteps`. Those intermediate tensors are useful for debugging and research diagnostics.

### 9.1 Expected tensor shapes

| Tensor | Expected shape |
|---|---|
| `x0` | `[B, 3, 32, 32]` |
| `timesteps` | `[B]` |
| `noise` | `[B, 3, 32, 32]` |
| `x_t` | `[B, 3, 32, 32]` |
| `predicted_noise` | `[B, 3, 32, 32]` |
| `loss` | scalar `[]` |

A shape mismatch is a hard implementation error. Do not silently resize, flatten, or broadcast the prediction to make the loss run.

---

## 10. Code package and execution

### 10.1 Directory structure

```text
IMAGEGEN-AI-Lesson-04/
├── lesson-04.md
├── README.md
├── requirements.txt
├── configs/
│   └── denoiser_cifar10.yaml
├── src/
│   └── imagegen/
│       ├── models/
│       │   ├── time_embedding.py
│       │   ├── residual_block.py
│       │   └── denoiser.py
│       ├── diffusion/
│       │   └── schedule.py
│       └── training/
│           └── objective.py
├── scripts/
│   └── model_smoke_test.py
├── tests/
│   └── test_model_architecture.py
└── outputs/
    ├── architecture_diagram.png
    └── smoke_test_results.json
```

### 10.2 Windows setup

Create a virtual environment with Python 3.11:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install a PyTorch build suitable for your NVIDIA driver and CUDA runtime by selecting the current Windows/Pip/CUDA combination on the official PyTorch installation page. Then install the remaining package dependencies:

```powershell
pip install -r requirements.txt
```

Official installer selector: <https://pytorch.org/get-started/locally/>

### 10.3 Run the end-to-end smoke test

```powershell
python scripts/model_smoke_test.py --device auto
```

The script creates a small batch of synthetic RGB tensors, runs the forward diffusion operation, predicts noise, computes MSE, backpropagates, clips gradients, and performs a few AdamW updates. It writes `outputs/smoke_test_results.json`.

To force CPU:

```powershell
python scripts/model_smoke_test.py --device cpu --batch-size 2 --steps 2
```

To force CUDA when available:

```powershell
python scripts/model_smoke_test.py --device cuda --batch-size 2 --steps 3
```

### 10.4 Run automated tests

```powershell
python -m pytest -q
```

The tests check:

- sinusoidal embedding shape and finiteness;
- deterministic embeddings for identical timesteps;
- distinct embeddings for different timesteps;
- residual block shape preservation and gradients;
- denoiser output shape;
- model dependence on timestep;
- rejection of out-of-range timesteps;
- finite gradients through the epsilon objective;
- scheduler input-shape validation.

---

## 11. Memory-aware experiment protocol for a 6 GB GPU

This is a design starting point, not a measured performance guarantee. The current automated tests may run on CPU; they do not certify that a particular batch size fits your local GPU.

Recommended order:

1. Run all tests on CPU first.
2. Run one CUDA smoke test with batch size 1 or 2.
3. Record peak allocated memory using `torch.cuda.max_memory_allocated()`.
4. Increase batch size gradually only after observing memory headroom.
5. Keep 32 × 32 resolution and the 64-channel width for the baseline.
6. Validate FP32 correctness before introducing automatic mixed precision.
7. Avoid retaining intermediate activations or predictions across training iterations unless required for logging.

For real CIFAR-10 training, use a data loader and a reproducible training loop. This lesson intentionally stops short of a full multi-epoch dataset-training run; the next architecture/data lessons will establish the complete training pipeline.

### Suggested GPU diagnostic snippet

```python
import torch

if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()
    # Run one forward and backward pass here.
    torch.cuda.synchronize()
    print("Peak allocated GiB:",
          torch.cuda.max_memory_allocated() / 1024**3)
    print("Peak reserved GiB:",
          torch.cuda.max_memory_reserved() / 1024**3)
```

---

## 12. Experimental protocol

A research-grade workflow needs controlled comparisons. Change one factor at a time, keep a baseline, and record seeds and configurations.

### Experiment 04-A — Does timestep conditioning change the output?

**Question:** For the same noisy image, does the network produce different predictions when given different timesteps?

**Method:** Fix one random input tensor, evaluate the model at two different valid timesteps, and compare outputs.

**Expected diagnostic:** With random initialized weights and a learned time pathway, outputs should generally differ. This verifies that the time input reaches the network; it does not establish that the model uses time meaningfully after training.

### Experiment 04-B — Does the model preserve the target shape?

**Question:** Does every supported batch produce an output with the same shape as the noise target?

**Method:** Test several batch sizes and spatial sizes, for example `[1,3,32,32]`, `[2,3,32,32]`, and `[2,3,64,64]`.

**Expected diagnostic:** The constant-resolution network should preserve height and width for arbitrary spatial dimensions compatible with the convolutions.

### Experiment 04-C — Does gradient flow reach all major components?

**Question:** Are gradients finite and nonzero through the time MLP, convolutional blocks, and output head?

**Method:** Compute the epsilon MSE and call `backward()`. Inspect parameter gradients by module.

**Expected diagnostic:** Trainable components should receive finite gradients for a non-degenerate batch. A missing gradient may indicate a disconnected conditioning or feature path.

### Experiment 04-D — Normalization comparison (future controlled experiment)

Compare GroupNorm against BatchNorm only after the baseline is stable. Hold data order, model width, optimizer, number of steps, and random seeds constant. Record loss curves and sample quality later; a lower training loss alone does not prove better generation.

---

## 13. Interpretation: what a successful smoke test does and does not mean

A successful smoke test establishes implementation properties:

- compatible tensor shapes;
- valid timestep handling;
- finite forward output and loss;
- gradient propagation;
- optimizer update execution.

It does **not** establish:

- convergence on CIFAR-10;
- generalization to unseen images;
- meaningful denoising;
- image quality;
- a competitive FID or Inception Score;
- a novel research contribution.

Those require data-driven training, fixed evaluation protocols, multiple seeds where appropriate, and comparisons to justified baselines.

---

## 14. Troubleshooting

| Symptom | Likely cause | Diagnostic / fix |
|---|---|---|
| `expected input channels` error | Input is not RGB or channel order is wrong | Confirm shape `[B,3,H,W]`; convert HWC to CHW before batching |
| timestep shape error | Scalar timestep passed for a batch | Pass a length-`B` tensor, one timestep per sample |
| timestep out of range | Index uses paper convention `1..T` | Convert to code indices `0..T-1` consistently |
| GroupNorm divisibility error | Channel count incompatible with group count | Use a divisor of the channel count; the supplied block selects a valid divisor |
| prediction and noise shapes differ | Architecture changed spatial/channel dimensions | Preserve 3 output channels and the input resolution |
| non-finite loss | Invalid inputs, unstable custom changes, or numerical issue | Check tensor finiteness, learning rate, dtype, and schedule values |
| CUDA out of memory | Batch/model/activation memory too large | Reduce batch size first; retain 32 × 32 inputs; use AMP only after FP32 validation |
| timestep outputs appear identical | Time pathway may be disconnected or model is in a special degenerate state | Inspect time projection gradients and compare multiple timesteps |

---

## 15. Research questions and assignments

### Conceptual questions

1. Why is the model conditioned on \(t\) instead of only \(x_t\)?
2. Why should the predicted noise have the same shape as the noisy image?
3. What information does a 3 × 3 convolution use at one layer, and how does its receptive field grow with depth?
4. What is the functional role of a residual shortcut?
5. Why is the time embedding expanded from one scalar into a vector?
6. What does GroupNorm normalize, and why might it be useful with small batches?
7. What is the difference between verifying gradient flow and demonstrating that a model has learned to denoise?

### Mathematical assignments

1. Derive the spatial output dimension formula for a 3 × 3 convolution with stride 1 and padding 1.
2. Write the sinusoidal embedding equations for dimension 8 and list the frequency indices.
3. Write the residual block's tensor shapes at each operation for input `[B,64,32,32]` and time vector `[B,256]`.
4. Express the time projection's output shape before and after reshaping to `[B,C,1,1]`.
5. Explain why adding a `[B,C,1,1]` tensor to `[B,C,H,W]` is valid broadcasting.

### Implementation assignments

1. Run `model_smoke_test.py` on CPU.
2. Run the complete test suite.
3. Run on the RTX 4050 with batch size 1, then 2 if successful.
4. Record model parameter count, training loss per smoke-test step, device, PyTorch version, and peak GPU memory.
5. Change `num_res_blocks` from 4 to 2 and compare parameter count and latency.
6. Change `base_channels` from 64 to 32 and compare peak memory.
7. Verify the model output has the same shape as its noise target for more than one batch size.

### Research log template

| Field | Record |
|---|---|
| Experiment ID | `L04-A` / `L04-B` / etc. |
| Date | YYYY-MM-DD |
| Git commit | commit hash |
| Python / PyTorch | exact versions |
| Device | CPU or GPU name |
| Configuration | YAML filename + overrides |
| Random seed | integer |
| Parameter count | measured value |
| Batch / image size | measured values |
| Peak allocated memory | GiB |
| Result | measured observation |
| Interpretation | what the evidence supports |
| Next change | one controlled change |

---

## 16. Readings and references

1. **Ho, J., Jain, A., & Abbeel, P. (2020).** *Denoising Diffusion Probabilistic Models.* NeurIPS 2020. <https://arxiv.org/abs/2006.11239>  
   Read the sections describing the reverse model parameterization and the noise-prediction objective. This is the primary diffusion reference for the lesson.

2. **He, K., Zhang, X., Ren, S., & Sun, J. (2016).** *Deep Residual Learning for Image Recognition.* CVPR 2016. <https://arxiv.org/abs/1512.03385>  
   Read the residual-learning formulation and identity shortcut discussion.

3. **Wu, Y., & He, K. (2018).** *Group Normalization.* ECCV 2018. <https://arxiv.org/abs/1803.08494>  
   Read the normalization definition and small-batch motivation.

4. **Vaswani, A. et al. (2017).** *Attention Is All You Need.* NeurIPS 2017. <https://arxiv.org/abs/1706.03762>  
   Review sinusoidal positional encodings as a related representation technique. The embedding use in this lesson is a diffusion timestep encoding, not a claim that the CNN is a Transformer.

5. **Nichol, A. Q., & Dhariwal, P. (2021).** *Improved Denoising Diffusion Probabilistic Models.* ICML 2021. <https://arxiv.org/abs/2102.09672>  
   Read the architecture/training details and the later improvements. This is useful context for the next stages of model research.

---

## 17. Completion criteria

Mark Lesson 04 complete only when you can demonstrate all of the following:

- [ ] Explain the conditional noise-regression problem.
- [ ] Explain why timestep information is needed.
- [ ] Derive the sinusoidal embedding shape and formula.
- [ ] Explain the residual block and its time-conditioning path.
- [ ] Run the model smoke test successfully.
- [ ] Pass the automated tests.
- [ ] Record the parameter count and device details.
- [ ] Run at least one controlled architecture-size comparison.

---

## 18. Next lesson

**Lesson 05 — CNN Architecture and Receptive-Field Engineering for Diffusion**

Planned topics:

- convolutional feature hierarchies;
- receptive-field calculation in deeper networks;
- downsampling and upsampling operations;
- residual block design alternatives;
- normalization and activation ablations;
- compute and activation-memory estimation;
- why diffusion architectures need multiscale information;
- preparing the transition from the constant-resolution CNN to a U-Net.

**Next deliverable:** a documented architecture comparison and a tested multiscale feature-extraction prototype. The complete U-Net implementation will follow after the multiscale design is understood.

---

**End of Lesson 04 — IMAGEGEN-AI Research Curriculum**

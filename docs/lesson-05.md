# IMAGEGEN-AI — Lesson 05

## CNN Architecture and Receptive-Field Engineering

**Programme:** Research-grade image generation with diffusion models  
**Phase:** 01 — Mathematical and architectural foundations  
**Lesson:** 05  
**Level:** Advanced undergraduate / beginning graduate research  
**Primary framework:** PyTorch  
**Target experiment:** 32 × 32 RGB denoising on CIFAR-10-shaped tensors  
**Hardware target:** NVIDIA RTX 4050 Laptop GPU, 6 GB VRAM  
**Status:** Architecture prototype, not yet a trained image generator

---

## Abstract

A diffusion model's denoising network must combine local visual evidence with context from a sufficiently large portion of the image. A stack of convolutions can learn local features, but repeated downsampling and multi-scale feature fusion make it easier to represent both fine spatial detail and broader structure. This lesson develops the CNN concepts needed for a compact diffusion U-Net: tensor-shape arithmetic, convolutional receptive fields, residual blocks, Group Normalization, downsampling, upsampling, and encoder–decoder skip connections.

The practical deliverable is a small, timestep-conditioned, two-level U-Net-style denoiser. It accepts a noisy RGB image and a diffusion timestep, and predicts a noise tensor with exactly the same shape as the input. It is deliberately a research prototype—not a reproduction of the full architecture used in large diffusion systems.

## Learning outcomes

By the end of this lesson, you should be able to:

1. Derive the output dimensions of a 2D convolution.
2. Calculate the theoretical receptive field and effective sampling jump along a sequential CNN path.
3. Explain why receptive field and effective receptive field are not identical concepts.
4. Explain the role of residual connections in optimization.
5. Explain why Group Normalization is useful when batch sizes are small.
6. Distinguish downsampling by strided convolution from upsampling by interpolation or transposed convolution.
7. Trace feature-map shapes through a multi-scale encoder–decoder.
8. Explain why U-Net-style skip connections preserve high-resolution information.
9. Run, test, and profile a timestep-conditioned multi-scale denoiser.
10. Formulate controlled architecture experiments with reproducible configurations.

## Prerequisites

- Lessons 01–04: generative modelling, DDPM forward process, epsilon-prediction objective, and a timestep-conditioned residual CNN.
- Python 3.11 recommended; Python 3.10+ should work.
- PyTorch and basic tensor operations.
- Familiarity with convolution, padding, stride, channels, and backpropagation.

## 1. Where this lesson fits in the model

Our model learns the mapping

\[
\epsilon_\theta(x_t,t) \approx \epsilon,
\]

where \(x_t\) is a noisy image, \(t\) is the diffusion timestep, and \(\epsilon\) is the Gaussian noise used to construct \(x_t\). Lesson 04 built a compact residual CNN. That model had a limited feature hierarchy. This lesson introduces a multi-scale architecture so the denoiser can process features at multiple spatial resolutions.

The target mapping remains unchanged:

\[
\epsilon_\theta : \mathbb{R}^{B\times 3\times H\times W}\times\mathbb{R}^{B}
\rightarrow \mathbb{R}^{B\times 3\times H\times W}.
\]

The architecture changes; the DDPM objective from Lesson 03 does not.

### Research distinction

A network that successfully executes a forward pass is not yet a useful generative model. We must separately establish:

- **Shape correctness:** outputs have the expected dimensions.
- **Optimization correctness:** gradients are finite and parameters update.
- **Denoising competence:** held-out noisy images are denoised better than trivial baselines.
- **Generative quality:** repeated reverse-process sampling produces coherent images.
- **Research value:** controlled experiments establish a meaningful advantage over a specified baseline.

The current lesson validates the first two properties and sets up architecture experiments. It does not claim generative quality.

## 2. Tensor geometry of convolutional networks

A feature tensor is conventionally represented in PyTorch as

\[
X\in\mathbb{R}^{B\times C\times H\times W},
\]

where \(B\) is batch size, \(C\) is channel count, and \(H,W\) are spatial dimensions.

A convolution changes the channel count and, depending on stride and padding, may change spatial dimensions. For one spatial dimension, the output size is

\[
L_{out}=\left\lfloor\frac{L_{in}+2p-d(k-1)-1}{s}+1\right\rfloor,
\]

where:

- \(L_{in}\): input length (height or width),
- \(k\): kernel size,
- \(s\): stride,
- \(p\): padding on each side,
- \(d\): dilation.

For a 3 × 3 convolution with stride 1, padding 1, and dilation 1:

\[
L_{out}=\left\lfloor\frac{L_{in}+2-2-1}{1}+1\right\rfloor=L_{in}.
\]

For a 3 × 3 convolution with stride 2 and padding 1:

\[
L_{out}=\left\lfloor\frac{L_{in}-1}{2}+1\right\rfloor
=\left\lceil\frac{L_{in}}{2}\right\rceil.
\]

Thus, an input of 32 × 32 becomes 16 × 16, while an input of 31 × 29 becomes 16 × 15. The implementation resizes decoder features to the *actual skip tensor size*, rather than assuming every spatial dimension is divisible by four. This avoids concatenation failures for odd image sizes.

### Channels and spatial resolution

A common design pattern is to increase channels as spatial resolution decreases:

- 32 × 32 at \(C\) channels,
- 16 × 16 at \(2C\) channels,
- 8 × 8 at \(4C\) channels.

The lower-resolution stages have fewer spatial positions but wider feature vectors. They can encode larger-scale context without keeping every layer at the original resolution.

## 3. Receptive field: how much image can a unit see?

The **theoretical receptive field** of a feature-map unit is the region of the input that can influence it through the network's computational graph.

Track two quantities along a sequential path:

- \(r_l\): receptive-field size at layer \(l\), measured in input pixels;
- \(j_l\): effective jump between adjacent positions at layer \(l\), measured in input pixels.

Initialize

\[
r_0=1,\qquad j_0=1.
\]

For a layer with kernel size \(k_l\), stride \(s_l\), and dilation \(d_l\):

\[
r_l=r_{l-1}+(k_l-1)d_lj_{l-1},
\]

\[
j_l=j_{l-1}s_l.
\]

### Worked example: contracting path

Consider the following sequence of 3 × 3 convolutions:

1. Stem convolution, stride 1.
2. Four stride-1 convolutions in the first encoder stage.
3. A stride-2 downsampling convolution.
4. Four stride-1 convolutions in the second encoder stage.
5. A second stride-2 downsampling convolution.
6. Four stride-1 bottleneck convolutions.

The theoretical receptive field progresses as follows:

| Stage boundary | Spatial jump \(j\) | Receptive field \(r\) |
|---|---:|---:|
| Input | 1 | 1 |
| Stem | 1 | 3 |
| Encoder 0 (four more convs) | 1 | 11 |
| Downsample 1 | 2 | 13 |
| Encoder 1 (four convs) | 2 | 29 |
| Downsample 2 | 4 | 33 |
| Bottleneck (four convs) | 4 | 65 |

A bottleneck unit on this path can theoretically depend on a 65 × 65 region of the original image, larger than the 32 × 32 CIFAR-10 input. Padding means some of that theoretical region lies outside the actual image. This does **not** mean every input pixel contributes equally.

### Theoretical versus effective receptive field

The theoretical receptive field describes possible paths of influence. The **effective receptive field** describes how strongly different input locations influence a particular output in practice. It can be investigated by gradients such as

\[
\left|\frac{\partial y_{c,i,j}}{\partial x_{c',u,v}}\right|.
\]

In many trained convolutional networks, influence is concentrated around the centre and decreases toward the theoretical boundary. Therefore, a large theoretical receptive field alone does not guarantee useful global context.

### Important limitation of the recurrence

The recurrence above is exact for a single sequential path. A U-Net contains branches and concatenations. A decoder feature can depend on both a deep encoder path and a high-resolution skip path. A single scalar receptive-field calculation cannot fully summarize that graph; the path-wise values must be considered together. Bilinear interpolation also combines neighbouring feature positions. The included calculator intentionally reports the encoder contracting path, not a complete graph-theoretic receptive field of the entire U-Net.

## 4. Residual blocks

A residual block learns a transformation \(F(x)\) and combines it with a shortcut:

\[
y=\phi(F(x)+S(x)),
\]

where \(S(x)\) is either the identity or a projection when channel counts differ, and \(\phi\) is an activation function.

For a time-conditioned block, a projected timestep embedding is added to the hidden feature map:

\[
h_1=\operatorname{Conv}_1(\operatorname{SiLU}(\operatorname{GN}_1(x))),
\]

\[
\tilde h_1=h_1+W_t\,\operatorname{SiLU}(e_t),
\]

\[
F(x,t)=\operatorname{Conv}_2(\operatorname{Dropout}(\operatorname{SiLU}(\operatorname{GN}_2(\tilde h_1)))),
\]

\[
y=\operatorname{SiLU}(F(x,t)+S(x)).
\]

The time vector is reshaped from \([B,C]\) to \([B,C,1,1]\) so it broadcasts over spatial locations. This gives the network global information about the noise level at every residual block.

Residual learning is useful because the block can learn a correction to its input instead of having to relearn an entirely new representation. Identity shortcuts also provide a direct route for gradient flow. Residual connections do not guarantee easier optimization in every architecture, but they are a well-established design component in deep CNNs.

## 5. Normalization under small batch constraints

The prototype uses Group Normalization (GN). GN partitions channels into groups and computes statistics within each sample and group. Unlike Batch Normalization, its statistics do not depend on the batch dimension.

This is relevant to image generation because memory-intensive models often use small batch sizes. With a 6 GB laptop GPU, batch sizes may be modest after accounting for activations, gradients, optimizer state, and temporary workspaces.

The implementation selects the largest valid group count not greater than the requested count that divides the channel count. This avoids invalid GroupNorm configurations when experimenting with narrow channel widths.

GN is not automatically optimal for every task. It is a well-motivated baseline for small-batch denoising models and should be held constant during initial architecture comparisons.

## 6. Downsampling and upsampling

### Downsampling

The prototype uses a learned 3 × 3 stride-2 convolution. It simultaneously reduces spatial resolution and changes channel count. The operation is learnable, but stride-based sampling can introduce aliasing if high-frequency content is not sufficiently filtered before subsampling. More careful anti-aliased downsampling is a possible later experiment.

### Upsampling

The decoder uses:

1. interpolation to the exact spatial size of the corresponding skip tensor;
2. a learned 3 × 3 convolution to mix channels and refine features.

The implementation supports bilinear or nearest-neighbour interpolation. Bilinear interpolation provides a smooth spatial resize; nearest-neighbour preserves values without interpolation but can create block-like patterns. A transposed convolution is another option, but poorly chosen kernel/stride combinations can create uneven overlap and checkerboard artifacts.

For this lesson, resize-convolution is selected because the output size is explicit and odd-size skip alignment is straightforward.

## 7. Encoder–decoder and U-Net-style skip connections

The architecture has two contracting stages, a bottleneck, and two expanding stages.

### Feature-map shape trace

For a batch of 4 RGB images at 32 × 32 and the default base width \(C=32\):

| Operation | Output tensor |
|---|---|
| Input | `[4, 3, 32, 32]` |
| Stem | `[4, 32, 32, 32]` |
| Encoder stage 0 | `[4, 32, 32, 32]` |
| Downsample 1 | `[4, 64, 16, 16]` |
| Encoder stage 1 | `[4, 64, 16, 16]` |
| Downsample 2 | `[4, 128, 8, 8]` |
| Bottleneck | `[4, 128, 8, 8]` |
| Upsample + skip 1 concatenation | `[4, 128, 16, 16]` |
| Decoder stage 1 | `[4, 64, 16, 16]` |
| Upsample + skip 0 concatenation | `[4, 64, 32, 32]` |
| Decoder stage 0 | `[4, 32, 32, 32]` |
| Noise prediction | `[4, 3, 32, 32]` |

Concatenation doubles the channel count at the point where decoder and encoder features are joined. A following residual block mixes those channels and returns to the target stage width.

### Why skip connections?

The encoder's high-resolution features preserve local spatial information. The bottleneck captures broader context after downsampling. The decoder must combine both:

- deep, context-rich features from the bottleneck;
- high-resolution features from earlier encoder stages.

Without the skip path, the decoder would have to reconstruct fine spatial structure using only the compressed low-resolution representation. Skip connections provide a direct path for this information. This encoder–decoder design follows the central U-Net idea of a contracting context path and an expanding localization path.

## 8. Architecture implemented in this lesson

The module `MultiScaleDenoiser` is deliberately compact:

- 3-channel input and 3-channel output by default;
- sinusoidal timestep embedding;
- timestep MLP;
- two residual blocks at each encoder stage;
- two residual blocks in the bottleneck;
- two residual blocks at each decoder stage;
- two learned stride-2 downsampling operations;
- two resize-convolution upsampling operations;
- GroupNorm and SiLU;
- direct epsilon/noise prediction, with no output `tanh`.

The output layer does not use `tanh`: the target Gaussian noise is not restricted to the interval \([-1,1]\). Clipping the predicted noise would unnecessarily constrain the regression output.

### Architecture diagram

![Multi-scale denoiser architecture](outputs/multiscale_architecture.png)

The feature hierarchy is illustrated in `outputs/feature_hierarchy.png`.

### Parameter count

Use the included `shape_report.py` to calculate the exact trainable parameter count for the chosen base width. Parameter count scales nonlinearly with channel width because convolution weights contain products of input and output channel counts. Doubling all feature widths can increase convolution parameter and compute costs by approximately a factor of four, although exact ratios depend on fixed-width embeddings and projection layers.

## 9. Practical implementation

### 9.1 Install the environment

Use a dedicated virtual environment. Install a PyTorch build compatible with your local NVIDIA driver and CUDA runtime using the official selector: <https://pytorch.org/get-started/locally/>.

From the extracted lesson folder:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Verify CUDA separately:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

### 9.2 Run the shape report

```powershell
python experiments/shape_report.py
```

This prints tensor shapes at the encoder, bottleneck, decoder, and output head.

### 9.3 Run the receptive-field report

```powershell
python experiments/receptive_field_report.py
```

The output is also saved to `outputs/receptive_field_report.json`.

### 9.4 Run the synthetic training smoke experiment

Start with a conservative channel width and batch size:

```powershell
python experiments/run_smoke_experiment.py --base-channels 16 --batch-size 2 --steps 3 --device auto
```

Then, after inspecting GPU memory, try the default width:

```powershell
python experiments/run_smoke_experiment.py --base-channels 32 --batch-size 4 --steps 3 --device auto
```

This experiment creates random synthetic images, samples timesteps, applies the DDPM forward marginal, predicts noise, computes MSE, backpropagates, and updates parameters. It is a smoke test only. It does not download CIFAR-10 and it does not establish that the model has learned meaningful images.

### 9.5 Compare model widths

```powershell
python experiments/compare_widths.py --widths 8 16 32 --batch-size 2 --device auto
```

This measures inference latency and, when CUDA is available, peak allocated GPU memory. Compare runs on the same machine and under similar background load.

### 9.6 Run tests

```powershell
pytest -q
```

The tests validate output shapes, odd spatial dimensions, timestep embeddings, downsampling geometry, receptive-field arithmetic, deterministic forward sampling with supplied noise, invalid timestep handling, and gradient/optimizer flow.

## 10. Memory and compute engineering for a 6 GB GPU

Activation memory is often the limiting factor during CNN training. A rough activation tensor size is

\[
M=B\times C\times H\times W\times b,
\]

where \(b\) is bytes per element (4 for FP32, 2 for FP16/BF16). This estimate is only one tensor; training stores multiple activations and gradients, while parameters and optimizer states consume additional memory.

Practical sequence:

1. Verify the forward pass with `base_channels=16`, batch size 2.
2. Check the peak allocated CUDA memory reported by the script.
3. Increase one variable at a time: batch size *or* channel width.
4. Consider autocast only after FP32 correctness is established.
5. Add gradient accumulation if a larger effective batch is needed without increasing per-step activation memory.
6. Use `optimizer.zero_grad(set_to_none=True)` to reduce unnecessary gradient-buffer writes.
7. Do not assume that a model fitting in inference mode will fit in training mode.

The recommended configuration is a starting point, not a hardware guarantee. Actual VRAM availability varies with display usage, background processes, driver state, and PyTorch workspaces.

## 11. Controlled research experiments

Do not change several architectural variables in one experiment. Use a fixed seed, data order, noise schedule, optimizer, training budget, and evaluation procedure unless the experiment specifically studies one of them.

### Experiment A — Base channel width

Compare `base_channels ∈ {16, 24, 32}`. Measure:

- parameter count;
- peak VRAM;
- step time;
- training epsilon-MSE;
- validation epsilon-MSE.

### Experiment B — Upsampling method

Compare bilinear resize-convolution with nearest resize-convolution. Keep all other parameters fixed. Inspect output artifacts and validation loss; do not infer superiority from a single random sample.

### Experiment C — Skip connection ablation

Create a controlled variant that removes or replaces encoder–decoder concatenation. This requires an explicit architecture change. Compare validation objective and qualitative denoising under identical noise/timestep inputs.

### Experiment D — Downsampling method

Compare stride-2 convolution with a low-pass filtering step followed by subsampling. Measure aliasing-sensitive behaviour and validation performance. The low-pass method should be specified exactly and should not silently change the effective receptive field or feature width.

### Experiment log template

| Field | Record |
|---|---|
| Experiment ID | e.g. L05-A-01 |
| Hypothesis | One falsifiable statement |
| Changed variable | One architectural variable |
| Fixed variables | Dataset, seed, schedule, optimizer, steps, etc. |
| Parameters | Exact count |
| GPU / precision | Exact hardware and dtype |
| Peak VRAM | Measured value |
| Step time | Median over specified steps |
| Train / validation loss | Record both |
| Observations | Quantitative and qualitative |
| Conclusion | Supported, unsupported, or inconclusive |

## 12. Common failure modes and diagnostics

| Symptom | Likely cause | Diagnostic / remedy |
|---|---|---|
| Skip concatenation size mismatch | Decoder resize does not target the actual skip shape | Interpolate using `skip.shape[-2:]` |
| GroupNorm error | Group count does not divide channel count | Select a valid divisor of channels |
| Output has wrong channel count | Output head configuration is inconsistent | Ensure output channels match the epsilon target |
| CUDA out-of-memory | Batch, width, or activation storage too large | Reduce batch or base width; then evaluate autocast/checkpointing |
| Loss becomes NaN | Invalid schedule, unstable dtype, or numerical issue | Check betas, input finiteness, gradients, and precision |
| Training loss falls but samples remain poor | Objective optimization does not guarantee good sampling | Validate reverse process, EMA, schedule, and sampling separately |
| Model ignores timestep | Time embedding is not wired into blocks or data timesteps lack diversity | Test outputs at multiple timesteps and inspect embedding path |
| Checkerboard-like texture | Uneven transposed-convolution overlap or aliasing | Compare resize-convolution and filtered downsampling |

## 13. Assessment

### Conceptual questions

1. Derive the output size of a 3 × 3, stride-2, padding-1 convolution for an input length of 31.
2. Compute receptive field and jump after the sequence `(3,1,1), (3,2,1), (3,1,1)` where each tuple is `(kernel, stride, dilation)`.
3. Explain why a U-Net uses both a bottleneck and high-resolution skip features.
4. Explain why GroupNorm is a reasonable initial choice for a small-batch diffusion experiment.
5. Why is the output layer linear rather than bounded by `tanh` when predicting Gaussian noise?
6. What is the difference between theoretical and effective receptive field?
7. Why must odd image dimensions be tested explicitly?

### Practical assignments

- [ ] Run the shape report and annotate each stage in your own words.
- [ ] Run all tests.
- [ ] Run the smoke experiment on CPU and, if available, CUDA.
- [ ] Record parameter count and peak VRAM for base widths 16 and 32.
- [ ] Calculate the contracting-path receptive field by hand and compare it with the script.
- [ ] Run one controlled upsampling comparison.
- [ ] Save your results in `docs/experiment_log.md`.

### Suggested rubric (100 points)

| Assessment | Points |
|---|---:|
| Correct derivations and shape arithmetic | 20 |
| Correct explanation of receptive field | 15 |
| Model implementation and readable code | 20 |
| Tests and reproducibility | 15 |
| Profiling and experiment log | 15 |
| Interpretation and limitations | 15 |

## 14. Research reading

1. **U-Net: Convolutional Networks for Biomedical Image Segmentation** — Olaf Ronneberger, Philipp Fischer, Thomas Brox (2015). The foundational encoder–decoder architecture with a contracting path, expanding path, and skip connections. <https://arxiv.org/abs/1505.04597>
2. **Deep Residual Learning for Image Recognition** — Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun (2015/2016). Residual learning and identity shortcuts. <https://arxiv.org/abs/1512.03385>
3. **Group Normalization** — Yuxin Wu and Kaiming He (2018). Normalization independent of batch size. <https://arxiv.org/abs/1803.08494>
4. **Denoising Diffusion Probabilistic Models** — Jonathan Ho, Ajay Jain, Pieter Abbeel (2020). The diffusion objective and image synthesis setting motivating the denoiser. <https://arxiv.org/abs/2006.11239>

## 15. Lesson summary

This lesson expanded the denoiser from a single-resolution residual CNN into a compact multi-scale encoder–decoder. The key engineering ideas are:

- shape arithmetic must be explicit;
- downsampling increases the input-space jump and receptive field;
- residual paths support stable deep feature transformations;
- GroupNorm is practical under small batch constraints;
- skip connections bring high-resolution encoder features into the decoder;
- the network's output remains a same-shaped noise estimate;
- compute and memory must be measured rather than guessed.

**Next lesson:** Lesson 06 — Building the complete diffusion U-Net, integrating attention at selected resolutions, and connecting the model to a reproducible CIFAR-10 training pipeline.

---

## Citation and attribution note

This lesson is an educational implementation and synthesis. It is not an exact reproduction of the original U-Net, ResNet, or DDPM implementations. Use the cited primary papers for the original architectural and experimental details.

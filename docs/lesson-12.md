# IMAGEGEN-AI — Lesson 12
## Class-Conditional Evaluation and Research Ablations

**Phase 02 · Advanced generative modelling · File-only lesson**

### Learning objectives

- Design reproducible class-conditional evaluation.
- Compute per-class and macro-averaged FID.
- Audit class coverage and sample counts.
- Compare CFG scales and sampler settings with matched seeds.
- Design controlled ablations and report limitations.

> Compatibility: this lesson evaluates image files exported by your Lesson 10/11 generation scripts. It does not assume a checkpoint serialization format or modify the model. A trained class-conditioned checkpoint is required to produce class-conditional samples; an unconditional checkpoint does not become class-conditional through evaluation.

## 1. Evaluation question

Does class conditioning produce samples that are both class-relevant and visually close to each real class distribution? Treat this as an empirical question, not an assumption.

Suggested hypotheses:
- CFG may improve class alignment over some range while reducing diversity at excessive scales.
- Fewer DDIM steps reduce sampling cost but may affect quality.
- Conditioning-dropout probability can change the learned conditional/unconditional balance.

## 2. Dataset folder contract

```text
evaluation_data/
├── real/{airplane,automobile,bird,cat,deer,dog,frog,horse,ship,truck}/
└── generated/{airplane,automobile,bird,cat,deer,dog,frog,horse,ship,truck}/
```

Use matching class names, RGB PNG/JPEG/WebP files, a fixed real reference split, and balanced generated sample counts. Do not mix training images into a held-out reference split unless explicitly documenting that protocol.

## 3. Metrics

### Per-class FID

\[FID_c=\|\mu_r-\mu_g\|_2^2+\operatorname{Tr}(\Sigma_r+\Sigma_g-2(\Sigma_r\Sigma_g)^{1/2})\]

Compute each class independently, then report macro-average and sample counts. Lower is generally better only under the same feature extractor, preprocessing, and evaluation protocol. FID is sample-size-sensitive; small sample sets produce unstable estimates.

### Coverage

\[Coverage=\frac{\#\{c:n_c>0\}}{10}\]

Coverage verifies that every requested class has files. It does not prove semantic correctness.

### Class alignment and diversity

For class alignment, use an independent CIFAR-10 classifier, and report its architecture, held-out accuracy, calibration, and training split. Do not use the diffusion model as its own evaluator. Assess diversity with within-class grids, duplicate checks, and nearest-neighbour inspection; FID alone does not establish diversity.

## 4. Controlled ablations

| Experiment | Factor | Suggested values | Hold constant |
|---|---|---|---|
| A | CFG scale | 0, 0.5, 1, 1.5, 2, 3, 5 | checkpoint, sampler, steps, seeds |
| B | DDIM steps | 10, 20, 50, 100, 250 | checkpoint, CFG, seeds |
| C | DDIM eta | 0, 0.25, 0.5, 1 | checkpoint, CFG, steps, seeds |
| D | Conditioning dropout | 0.05, 0.10, 0.20 | architecture, data, optimizer, training budget |
| E | Weight choice | EMA, online | checkpoint, sampler, labels, seeds |

Change one factor at a time unless running a documented factorial design. Use matched seed lists and equal generated samples per class.

## 5. Reproducibility record

Record checkpoint identifier and SHA-256, training step, EMA/online choice, class mapping, sampler, steps, CFG scale, guidance rescale, eta, seeds, resolution, samples per class, preprocessing, reference split, software versions, GPU, and exact commands. Fixed seeds do not guarantee bitwise determinism across hardware and software stacks.

## 6. Run workflow

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Audit the folders:

```powershell
python scripts/inspect_dataset.py --real-dir evaluation_data/real --generated-dir evaluation_data/generated --output outputs/dataset_audit.json
```

Compute class-wise FID:

```powershell
python scripts/evaluate_class_fid.py --real-dir evaluation_data/real --generated-dir evaluation_data/generated --output outputs/class_fid.json
```

Compare multiple experiment runs:

```powershell
python scripts/compare_runs.py --runs outputs/runs --real-dir evaluation_data/real --output outputs/run_comparison.csv
```

See README.md for the required `outputs/runs/<run_id>/metadata.json` and generated-folder schema.

## 7. Research report

Report research question, hypothesis, model/checkpoint, dataset split, variables, sample counts, per-class FID, macro FID, coverage, independent classifier alignment if available, visual observations, runtime, hardware, limitations, and conclusion.

## 8. Limitations

- FID from small sample sets is not a robust final benchmark.
- Feature extractor and preprocessing affect the score.
- Folder labels are assigned by the generation pipeline and are not semantically verified.
- This package does not train a classifier, diffusion model, or generate images.
- It does not automatically invoke Lesson 10/11 scripts because local CLI contracts may differ.

## References

1. Heusel et al., *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium*, NeurIPS 2017. https://arxiv.org/abs/1706.08500
2. Kynkäänniemi et al., *Improved Precision and Recall Metric for Assessing Generative Models*, NeurIPS 2019. https://arxiv.org/abs/1904.06991
3. Ho and Salimans, *Classifier-Free Diffusion Guidance*, 2022. https://arxiv.org/abs/2207.12598
4. Nichol and Dhariwal, *Improved Denoising Diffusion Probabilistic Models*, ICML 2021. https://arxiv.org/abs/2102.09672

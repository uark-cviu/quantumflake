<div align="center">

<h1>CLIFF: Continual Learning for Incremental Flake Features in 2D Material Identification</h1>

<p>
  <a href="https://www.sankalppandey.tech/">Sankalp Pandey</a><sup>1</sup>,
  <a href="https://ngxbac.github.io/">Xuan Bac Nguyen</a><sup>1</sup>,
  <a href="https://www.boryslab.com/people-1">Nicholas Borys</a><sup>2</sup>,
  <a href="https://physics.uark.edu/directory/index/uid/hchurch/name/Hugh+Churchill/">Hugh Churchill</a><sup>3</sup>,
  <a href="https://engineering.uark.edu/electrical-engineering-computer-science/electrical-engineering-faculty/uid/khoaluu/name/Khoa+Luu/">Khoa Luu</a><sup>1</sup>
</p>

<p>
  <sup>1</sup> Quantum AI Lab, University of Arkansas<br>
  <sup>2</sup> Department of Physics and Astronomy, University of Utah<br>
  <sup>3</sup> Department of Physics, University of Arkansas
</p>

[![arXiv](https://img.shields.io/badge/arXiv-2508.17261-b31b1b)](https://arxiv.org/abs/2508.17261)

<p><em>An earlier version appeared at the NeurIPS 2025 AI4Mat Workshop.</em></p>

</div>

![CLIFF training overview showing the prompt pool, frozen vision transformer, CLIFF head, and distillation teacher.](./assets/cliff-training.png)

*Figure 2 from the [CLIFF paper](https://arxiv.org/html/2508.17261v4#S3.F2).*

---

This repository provides **training and inference code** for CLIFF. Given an optical microscopy crop of a flake, CLIFF predicts its material and thickness across the classes it has learned so far.

## Abstract

Optical microscopy supports rapid flake screening, but similar optical signatures make layer counts difficult to distinguish. A classifier that learns from a new material also needs to retain what it has learned about earlier materials. CLIFF addresses this with a shared backbone, material-specific prompt pools and residual heads, and memory replay with knowledge distillation. On a grouped four-material benchmark, CLIFF achieves higher mean accuracy across stages, higher final accuracy, and lower average forgetting than naive fine-tuning and Learning-to-Prompt (L2P) across three seeds.

## Method

CLIFF trains a ViT-B/16 backbone and a base classifier on a reference material, then freezes both. For each incoming material, it learns a prompt pool, a material embedding, and a residual classifier. Replay and distillation help retain earlier classes during training. At inference, the model scores the same crop using each seen material's prompt pool and classifier, then selects the highest-scoring material–thickness pair. [Read the paper](https://arxiv.org/abs/2508.17261).

## Installation

Use Python 3.10.

```sh
git clone https://github.com/uark-cviu/quantumflake.git
cd quantumflake/cliff

python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

The training commands default to CUDA. Pass `--device cpu` to run on CPU. Training downloads the official [DeiT-Base initialization](https://github.com/facebookresearch/deit) through PyTorch Hub on first use. For an offline installation, point `--pretrained-weights` to a local copy of that checkpoint.

## Data

Provide already localized flake crops in the following layout. The material names are `BN`, `Graphene`, `MoS2`, and `WTe2`. The thickness directory prefixes are `Few`, `Mono`, and `Thick`.

```text
data/grouped/
  manifest.csv
  crops/
    BN/
      train/
        Few_BN/
          example.png
      val/
      test/
```

The included [benchmark manifest](split-manifest.csv) records the exact destination and original archive entry for each crop. If you have the processed crop archive used by CLIFF, rebuild the benchmark with:

```sh
python prepare_grouped_split.py PATH_TO_CROP_ARCHIVE.zip data/grouped --seed 42
cmp split-manifest.csv data/grouped/manifest.csv
```

The benchmark has 4,423 training, 1,409 validation, and 1,368 test crops from 2,070 groups. Groups are derived from source filenames and merged when decoded RGB crops are identical. The raw microscopy dataset is available from [Masubuchi et al. on Figshare](https://doi.org/10.6084/m9.figshare.11881053). The split script expects the processed crop archive described above. This code release includes the split manifest and class counts, with image pixels supplied by the user.

For a custom crop dataset, provide a CSV with `path` relative to the crop root and `source_image_id` shared by crops from the same source micrograph. Optional `sample_id`, `substrate_region_id`, and `batch_id` fields let the audit check additional grouping levels.

## Quick start

### Train CLIFF

Use the grouped crops and manifest described above. This command trains the default four-material sequence and saves one checkpoint per stage.

```bash
python main.py --data-path data/grouped/crops \
    --split-manifest data/grouped/manifest.csv \
    --seed 42 --output runs/cliff-seed42
```

### Predict a material and thickness

Pass a stage checkpoint and a localized flake crop.

```bash
python inference.py runs/cliff-seed42/stage-4.pth path/to/crop.png
```

The command prints the predicted material, thickness category, and joint class as JSON.

## Reproduce the experiments

The main comparison trains for 15 epochs per material, with BN → Graphene → MoS₂ → WTe₂, and seeds 42, 43, and 44. Each run writes a checkpoint per stage and a validation accuracy matrix. The test command scores those checkpoints on the held-out partition.

```sh
for seed in 42 43 44; do
  for method in cliff finetune l2p; do
    run="runs/paper/${method}-seed${seed}"
    if [ "$method" = cliff ]; then
      set -- main.py
    else
      set -- run_baselines.py "$method"
    fi
    python "$@" --data-path data/grouped/crops \
      --split-manifest data/grouped/manifest.csv --seed "$seed" --output "$run" || exit
    python evaluate.py "$method" --run "$run" --seed "$seed" \
      --data-path data/grouped/crops --split-manifest data/grouped/manifest.csv \
      --output "$run/test-metrics.json" || exit
  done
done
```

### Ablations and metrics

Use the same CLIFF training command with a fresh output directory for each seed and variant:

| Experiment | Training option |
| --- | --- |
| Remove distillation | `--ablation no-kd` |
| Remove replay and distillation | `--ablation no-replay` |
| Remove prompts | `--ablation no-prompts` |
| Remove base logits from incremental head scores | `--ablation no-residual` |
| Vary replay capacity per material–thickness class | `--memory-size 20` (also 40, 60, 80, and default 100) |
| Change arrival order | `--materials BN WTe2 MoS2 Graphene` |

These experiments use the validation metrics written by `main.py`. Rows of the accuracy matrix correspond to completed training stages, and columns follow the material arrival order. Accuracy requires both labels to be correct. `continual_metrics.py` computes mean average accuracy (MAA), mean first-task accuracy (MFT), mean final accuracy (MFN), backward transfer (BWT), and average forgetting (AF). The paper reports means and sample standard deviations across seeds. Numerical results can vary across GPU environments.

## Citation

Please cite [Pandey et al., *CLIFF: Continual Learning for Incremental Flake Features in 2D Material Identification*](https://arxiv.org/abs/2508.17261). The microscopy data are from [Masubuchi et al.](https://doi.org/10.1038/s41699-020-0137-z). The backbone uses [timm](https://github.com/huggingface/pytorch-image-models) and [DeiT](https://github.com/facebookresearch/deit). The L2P baseline is a PyTorch implementation of [Learning to Prompt for Continual Learning](https://openaccess.thecvf.com/content/CVPR2022/html/Wang_Learning_To_Prompt_for_Continual_Learning_CVPR_2022_paper.html).

```bibtex
@misc{pandey2025cliff,
  title={{CLIFF}: Continual Learning for Incremental Flake Features in {2D} Material
         Identification},
  author={Pandey, Sankalp and Nguyen, Xuan Bac and Borys, Nicholas and Churchill,
          Hugh and Luu, Khoa},
  year={2025},
  eprint={2508.17261},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  note={Extended version of the {NeurIPS} 2025 {AI4Mat} Workshop paper},
  url={https://arxiv.org/abs/2508.17261}
}
```

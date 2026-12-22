# LapFlow: Laplacian Multi-scale Flow Matching for Generative Modeling

Official PyTorch implementation for the ICLR 2026 paper:

**Zelin Zhao, Petr Molodyk, Haotian Xue, Yongxin Chen**

<div align="center">
  <a href="https://arxiv.org/abs/2602.19461">Paper</a>
  &nbsp;|&nbsp;
  <a href="https://iclr.cc/virtual/2026/poster/10007763">ICLR 2026 Poster</a>
</div>

<br>
<div align="center">
  <img width="1000" alt="LapFlow overview" src="assets/model_diagram.png"/>
</div>

> **Abstract**
> In this paper, we present Laplacian multiscale flow matching (LapFlow), a novel framework that enhances flow matching by leveraging multi-scale representations for image generative modeling. Our approach decomposes images into Laplacian pyramid residuals and processes different scales in parallel through a mixture-of-transformers (MoT) architecture with causal attention mechanisms. Unlike previous cascaded approaches that require explicit renoising between scales, our model generates multi-scale representations in parallel, eliminating the need for bridging processes. The proposed multi-scale architecture not only improves generation quality but also accelerates the sampling process and promotes scaling flow matching methods. Through extensive experimentation on CelebA-HQ and ImageNet, we demonstrate that our method achieves superior sample quality with fewer GFLOPs and faster inference compared to single-scale and multi-scale flow matching baselines. The proposed model scales effectively to high-resolution generation (up to 1024x1024) while maintaining lower computational overhead.

## Highlights

- Laplacian pyramid decomposition in latent space for high-resolution generation.
- Parallel multi-scale prediction with a mixture-of-transformers (MoT) architecture.
- Causal attention across scales without explicit renoising / bridging stages.
- Better quality-efficiency trade-off than single-scale and cascaded flow baselines.
- Strong scaling behavior from `256x256` to `1024x1024`.

## What To Run In This Repo

This repository currently contains both the main LapFlow code and historical baseline code used during development. For the paper's main multi-scale model, the most relevant entry points are:

- `feb12_train_ours.py`: main training script for LapFlow.
- `feb12_test_ours.py`: sampling, FID, NFE, and timing evaluation.
- `models/MultiScaleDiT.py`: multi-scale DiT / MoT architecture.
- `sampler/ours_sample.py`: LapFlow sampling utilities.
- `pytorch_fid/`: FID computation utilities.
- `old_baselines/`: reference implementations kept for comparison only.

If you are looking for the LapFlow implementation, start from `feb12_train_ours.py`, `feb12_test_ours.py`, and `models/MultiScaleDiT.py`.

## Installation

The codebase is developed for Python `3.10` with CUDA-enabled PyTorch. There is currently no top-level `requirements.txt`, so please install the core dependencies manually:

```bash
pip install torch torchvision timm diffusers transformers accelerate wandb \
    omegaconf torchdiffeq lmdb opencv-python pillow tqdm
```

Depending on your environment, you may also want to install optional acceleration libraries such as `xformers`.

## Dataset Preparation

The paper reports results primarily on CelebA-HQ and ImageNet, while the codebase also retains support for FFHQ and LSUN variants used in earlier experiments.

- `celeba_256` / higher-resolution CelebA-HQ:
  prepare LMDB-style data under paths such as `data/celeba-lmdb` or your custom `--datadir`.
- `ffhq_256`:
  prepare LMDB data, e.g. `data/ffhq/ffhq-lmdb`.
- `lsun_church`, `lsun_bedroom`:
  prepare LSUN data under your chosen `--datadir`.
- `imagenet_256`:
  place the ImageNet training set under a path such as `data/imagenet/train`.

For FID evaluation, dataset statistics are expected under `pytorch_fid/`. You can generate them with:

```bash
python pytorch_fid/compute_dataset_stat.py \
  --dataset <dataset_name> \
  --datadir <path_to_images> \
  --image_size <image_size> \
  --save_path <output_stat_path>
```

## Training

### Joint LapFlow Training With MoT

The main paper model uses the multi-scale DiT with `--use_mot` and causal masking. A typical training command is:

```bash
accelerate launch --multi_gpu --num_processes 8 feb12_train_ours.py \
  --exp <exp_name> \
  --dataset <dataset_name> \
  --datadir <path_to_data> \
  --batch_size <batch_size> \
  --num_epoch <num_epochs> \
  --image_size <256_or_512_or_1024> \
  --f 8 \
  --num_in_channels 4 \
  --num_out_channels 4 \
  --nf 256 \
  --ch_mult 1 2 3 4 \
  --attn_resolutions 16 8 4 \
  --num_res_blocks 2 \
  --lr <learning_rate> \
  --scale_factor 0.18215 \
  --model_type DiT-B/2 \
  --num_classes <num_classes> \
  --label_dropout <label_dropout> \
  --num_levels <2_or_3> \
  --time_segments 0.33 0.67 \
  --use_mot \
  --use_mask \
  --save_content \
  --save_ckpt_every 50 \
  --use_grad_checkpointing
```

Notes:

- `--num_levels 2` is the default practical setup for `256x256`.
- The current public training wrapper directly supports `2`- and `3`-level workflows.
- Checkpoints and configs are saved to `saved_info/latent_flow/<dataset>/<exp>/`.

### Progressive / Ablation Training

The code also supports non-MoT progressive training and ablations:

- `--use_mot` disabled: stage-wise training across scales.
- `--scale_selector`: choose which scale to optimize in progressive training.
- `--use_lfm`: fallback to the latent flow matching baseline.
- `--variance_aware`, `--use_rope`, `--use_mask`: ablation switches used in experiments.

## Evaluation And Sampling

Use `feb12_test_ours.py` for sampling and evaluation:

```bash
python feb12_test_ours.py \
  --exp <exp_name> \
  --dataset <dataset_name> \
  --epoch_id <epoch_or_best> \
  --image_size <resolution> \
  --f 8 \
  --num_in_channels 4 \
  --num_out_channels 4 \
  --nf 256 \
  --ch_mult 1 2 3 4 \
  --attn_resolutions 16 8 4 \
  --num_res_blocks 2 \
  --model_type DiT-B/2 \
  --num_classes <num_classes> \
  --label_dropout <label_dropout> \
  --num_levels <2_or_3> \
  --time_segments 0.33 0.67 \
  --use_mot \
  --use_mask \
  --n_sample 50000 \
  --compute_fid
```

Useful options:

- `--compute_fid`: compute FID after sampling.
- `--compute_nfe`: report the number of function evaluations for adaptive solvers.
- `--measure_time`: benchmark sampling latency.
- `--cfg_scale`: classifier-free guidance strength.
- `--method`: choose the solver, e.g. `dopri5`, `heun`, `euler`.
- `--use_karras_samplers`: use fixed-step Karras-style samplers.

Generated samples are written to `generated_samples/`.

## Main Findings From The Paper

LapFlow shows that the best number of scales depends on resolution:

| Resolution | Latent Size | Best Scale Setting | FID |
| --- | --- | --- | ---: |
| `256x256` | `32x32` | 2 scales (`32 -> 16`) | **3.53** |
| `512x512` | `64x64` | 3 scales (`64 -> 32 -> 16`) | **4.04** |
| `1024x1024` | `128x128` | 4 scales (`128 -> 64 -> 32 -> 16`) | **5.45** |

The `1024x1024` 4-scale number is a paper result; the current public `feb12_train_ours.py` / `feb12_test_ours.py` workflow directly exposes `2`- and `3`-level configurations.

Additional observations discussed in the paper:

- Too many scales at low latent resolution can hurt performance because the coarsest latent becomes too small to preserve stable semantics.
- Balanced temporal segmentation improves multi-scale generation quality.
- The multi-scale MoT design reduces effective attention cost while improving sample quality and inference speed.

## Citation

If you find this repository useful in your research, please cite:

```bibtex
@article{zhao2026lapflow,
  title={Laplacian Multi-scale Flow Matching for Generative Modeling},
  author={Zhao, Zelin and Molodyk, Petr and Xue, Haotian and Chen, Yongxin},
  journal={arXiv preprint arXiv:2602.19461},
  year={2026}
}
```

## Acknowledgments

This codebase builds on and borrows ideas or components from several excellent open-source projects, including:

- [LFM](https://github.com/VinAIResearch/LFM?tab=readme-ov-file)
- [DiT](https://github.com/facebookresearch/DiT)
- [EDM](https://github.com/NVlabs/edm)
- [guided-diffusion / ADM](https://github.com/openai/guided-diffusion)
- [Pyramid Flow](https://github.com/jy0205/Pyramid-Flow)
- [NVAE](https://github.com/NVlabs/NVAE)

We thank the original authors for making their code publicly available.

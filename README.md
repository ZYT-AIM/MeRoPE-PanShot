# MeRoPE-PanShot

[Project](https://qiaozhijian.github.io/merope/) · [Core and citation](https://github.com/ZYT-AIM/MeRoPE#citation) · [Weights](#download-weights) · [Video demos](#video-demos) · [Run the demo](#run-the-demo)

Default PanShot training and evaluation for MeRoPE. The camera adapter comes from the [MeRoPE core](https://github.com/ZYT-AIM/MeRoPE). The dataset reader, frozen Wan2.1-T2V-1.3B backbone, and diffusion pipeline come from UCPE's public DiffSynth integration. [UCPE](https://github.com/chengzhag/UCPE) · [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)

## Video demos

Watch four generated clips with different horizontal fields of view, or [view them together](https://qiaozhijian.github.io/merope/#panshot).

[Snowfield · 158°](https://qiaozhijian.github.io/media/merope/videos/panshot/1jVPI3bNCBc-5-0-yaw_pitch_aug_0-fov158-xi1.37.mp4) ·
[Indoor scene · 138°](https://qiaozhijian.github.io/media/merope/videos/panshot/N86s7huyYxo-20-1-yaw_aug_0-fov138-xi0.79.mp4) ·
[Low light · 118°](https://qiaozhijian.github.io/media/merope/videos/panshot/Uc4HHLh0ncM-4-0-yaw_pitch_aug_0-fov118-xi0.74.mp4) ·
[Greenhouse · 177°](https://qiaozhijian.github.io/media/merope/videos/panshot/aQVLCO-OOqM-7-0-no_rot_aug_0-fov177-xi1.66.mp4)

## Model

| Checkpoint | Backbone | Camera blocks (zero-based) | Camera heads × width | Positional encoding channels per head | Latent channels |
| --- | --- | --- | --- | --- | --- |
| PanShot 10k | Wan2.1 T2V-1.3B | 0–29 | 1 × 192 | 36 disparity + 36 rotation + 24 translation + 0 time + 48 x + 48 y | 16 |

## Download weights

Follow [installation](docs/install.md) to obtain [Wan2.1 T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B). In the MeRoPE-PanShot directory, download the [10k camera adapter](https://huggingface.co/ZYT-AI/MeRoPE#panshot) (70.93 MB) and verify its checksum.

```bash
hf download ZYT-AI/MeRoPE MeRoPE-PanShot-10k.safetensors --local-dir .
sha256sum --check weights.sha256
```

## Reproduction

Run the [cache](panshot/cache.py), [training](panshot/train.py), [generation](panshot/generate.py) and [evaluation](panshot/evaluate.py) modules from the repository root. The [pipeline](panshot/pipeline.py) connects MeRoPE to Wan and loads the adapter.

1. [Install the environment and download Wan2.1](docs/install.md)
2. [Download PanShot from UCPE and cache features](docs/data.md)
3. [Train on one or more nodes and export the adapter](docs/training.md)
4. [Generate and evaluate 272 test videos](docs/evaluation.md)

## Run the demo

With the [adapter](#download-weights) and Wan weights in place, generate an 81-frame forest shot at **480 × 832** (height × width), 16 FPS. The demo uses a synthetic forward motion and a 90° pinhole camera. It needs no PanShot files.

```bash
export ADAPTER="$PWD/MeRoPE-PanShot-10k.safetensors"
python -m panshot.generate --demo --wan "$WAN_ROOT" --adapter "$ADAPTER" --output output/demo
```

Open `output/demo/demo.mp4`. Edit the caption and camera in [`demo_clip()`](panshot/generate.py) to try a different shot.

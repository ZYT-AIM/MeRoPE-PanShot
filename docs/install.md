# Installation

Use Linux, Python 3.12 and a BF16-capable NVIDIA GPU. Clone [MeRoPE](https://github.com/ZYT-AIM/MeRoPE) alongside this checkout and use the core API with `grid_channels`. Run all `python -m` and `torchrun` commands from the MeRoPE-PanShot root. The paths below select the DiffSynth and Equilib code bundled with UCPE. UCPE's full requirements pin a different PyTorch version.

```bash
git clone https://github.com/ZYT-AIM/MeRoPE.git
git clone https://github.com/ZYT-AIM/MeRoPE-PanShot.git
cd MeRoPE-PanShot
python3.12 -m venv ../panshot-env
source ../panshot-env/bin/activate
python -m pip install -r requirements.txt
export MEROPE_ROOT="$(cd ../MeRoPE && pwd)"
export UCPE_ROOT="$PWD/../UCPE"
git clone https://github.com/chengzhag/UCPE.git "$UCPE_ROOT"
git -C "$UCPE_ROOT" checkout 6c0df43dc177e3129fa15d0830d07eb68a1bf72a
export PYTHONPATH="$UCPE_ROOT:$UCPE_ROOT/thirdparty/equilib:$MEROPE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export WAN_ROOT="$UCPE_ROOT/models/Wan-AI/Wan2.1-T2V-1.3B"
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir "$WAN_ROOT"
```

**Attention backend.** The reference generation used FlashAttention 2.8.1 in the Wan backbone. For a matching run, use a compatible wheel or build it with a matching CUDA toolkit in the environment above. Leave FlashAttention 3 uninstalled because UCPE selects it first. The demo also works with PyTorch SDPA alone. Switching backends can change the generated frames and scores at a fixed seed.

```bash
python -m pip install ninja packaging wheel psutil
python -m pip install flash-attn==2.8.1 --no-build-isolation
python -c 'from diffsynth.models import wan_video_dit as m; print(m.FLASH_ATTN_2_AVAILABLE, m.FLASH_ATTN_3_AVAILABLE)'  # True False
```

Use Bash and run the remaining commands in the same environment. Install FFmpeg with libx264 for evaluation and 7-Zip for the dataset. Training starts from the Wan base model. For direct inference with the paper adapter, place `MeRoPE-PanShot-10k.safetensors` in this directory and check [its hash](../weights.sha256). MeRoPE weights are separate from the source.

```bash
python -c 'from panshot import MODEL_ID, cache, evaluate, generate, train; print(MODEL_ID)'
```

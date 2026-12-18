# PanShot data

After [installation](install.md), use the [PanShot dataset](https://huggingface.co/datasets/chengzhag/PanShot). Use a fresh data directory to keep the example poses in UCPE separate from the benchmark. UCPE provides both near-depth files.

```bash
export DATA_ROOT="$PWD/../panshot-data"
mkdir -p "$DATA_ROOT/PanFlow"
cp "$UCPE_ROOT"/data/UCPE/PanFlow/near_plane_depth-{train,test}.jsonl "$DATA_ROOT/PanFlow/"
hf download chengzhag/PanShot --repo-type dataset --local-dir "$DATA_ROOT/PanShot-7z"
(cd "$DATA_ROOT/PanShot-7z" && bash extract_panshot.sh)
```

Use the extracted 480 × 832 videos at 16 FPS. Training uses the first 24,000 entries in UCPE's caption order. Check that `PanShot/` contains `videos-train/`, `captioned-train.jsonl`, `meta-train/` and `pose-train/`. Evaluation needs the test captions, metadata, poses and `max_rotation-test.json`. The test loader keeps the 272 clips with the lowest maximum rotation out of 340. UCPE removes the initial yaw and divides each trajectory's translations by its near depth.

## Cache training features

Skip this section for generation and evaluation. The cache uses UCPE's [DiffSynth pipeline](https://github.com/chengzhag/UCPE/tree/6c0df43dc177e3129fa15d0830d07eb68a1bf72a/diffsynth) with the local Wan VAE and UMT5 weights. It writes one file per video under `PanShot/cache-Wan2.1-T2V-1.3B-train/`. Allow about 190 GiB for the full cache.

```bash
torchrun --standalone --nproc-per-node 8 -m panshot.cache \
  --data-root "$DATA_ROOT" --wan "$WAN_ROOT"
```

For one GPU use `python -m panshot.cache` with the same arguments. To use multiple nodes, substitute the [distributed launcher](training.md#multiple-nodes) and keep the cache arguments. Wait for every worker to finish. Reruns skip completed clips. The [trainer](training.md) checks IDs before the first update. Expect BF16 `input_latents` of shape `[16,21,60,104]` and `context` of shape `[512,4096]`.

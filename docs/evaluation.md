# Generation and evaluation

Complete [installation](install.md) and the [dataset download](data.md). Generation uses 50 denoising steps. Set `ADAPTER` as in the demo or use `ADAPTER=output/adapter.safetensors` after training. Scoring requires FFmpeg with libx264 and access to [VGGT-Ω](https://huggingface.co/facebook/VGGT-Omega) under its [license](https://github.com/facebookresearch/vggt-omega/blob/main/LICENSE). Authenticate with `hf auth login`. To match the paper, use 1B-512. The [upstream guidance](https://github.com/facebookresearch/vggt-omega#pretrained-models) recommends a separate 416 model for new benchmarks.

```bash
export OMEGA_ROOT="$PWD/../vggt-omega"
# Skip the clone if you already have this checkout.
git clone https://github.com/facebookresearch/vggt-omega.git "$OMEGA_ROOT"
git -C "$OMEGA_ROOT" checkout 48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6
export PYTHONPATH="$OMEGA_ROOT:$PYTHONPATH"
export OMEGA_WEIGHTS="$PWD/output/vggt_omega_1b_512.pt"
hf download facebook/VGGT-Omega vggt_omega_1b_512.pt --local-dir output
export ADAPTER="${ADAPTER:-MeRoPE-PanShot-10k.safetensors}"
```

## Single GPU

```bash
python -m panshot.generate --data-root "$DATA_ROOT" --wan "$WAN_ROOT" \
  --adapter "$ADAPTER" --output output/videos
python -m panshot.evaluate --data-root "$DATA_ROOT" --videos output/videos \
  --omega "$OMEGA_WEIGHTS" --output output/metrics.json
```

The evaluator uses UCPE's pinhole rectification with an FFmpeg CRF-16 round trip before VGGT-Ω. It reports clip-averaged RotErr, TransErr and CamMC, using one nonnegative translation scale per clip and the same ground-truth normalization for both trajectories. For a smoke test, pass `--limit 1` to generation and evaluation. The resulting score covers one clip. [UCPE license](../LICENSE-UCPE)

## Two nodes

Instead of the single-GPU commands, use the [launcher settings](training.md#multiple-nodes) on both nodes. Keep the same shared output directory. Run generation on both nodes, wait for both to finish, then launch scoring on both. Use a fresh directory for a new model or split.

```bash
torchrun --nnodes 2 --nproc-per-node 4 --node-rank "$NODE_RANK" \
  --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" -m panshot.generate \
  --data-root "$DATA_ROOT" --wan "$WAN_ROOT" --adapter "$ADAPTER" --output output/videos
```

```bash
torchrun --nnodes 2 --nproc-per-node 4 --node-rank "$NODE_RANK" \
  --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" -m panshot.evaluate \
  --data-root "$DATA_ROOT" --videos output/videos --omega "$OMEGA_WEIGHTS" --output output/metrics.json
```

Run once after all eight workers finish. Set `--aggregate` to the total number of scoring workers. The merger checks the expected IDs in every shard and averages the individual clips.

```bash
python -m panshot.evaluate --data-root "$DATA_ROOT" --aggregate 8 --output output/metrics.json
```

Check `clips`, `mean` and `per_clip` in `output/metrics.json`. The paper reports **RotErr 3.46, TransErr 9.42 and CamMC 11.53** over 272 clips. Pin the [attention backend](install.md) when comparing generated videos.

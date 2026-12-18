# Train the PanShot adapter

Start with [installation](install.md) and the [PanShot download](data.md). Only the camera branch is trained. The original Wan2.1 T2V-1.3B weights stay frozen. The paper uses 81 frames, 480 × 832 pixels, one clip per GPU, eight GPUs, BF16 mixed precision, gradient checkpointing and AdamW at 1e-4 for 10,000 updates.

## Two-step check

This path needs four cached training clips. Use the same `--limit` for cache and train. Reload the exported adapter in a fresh process with a synthetic camera.

```bash
python -m panshot.cache --data-root "$DATA_ROOT" --wan "$WAN_ROOT" --limit 4
python -m panshot.train --data-root "$DATA_ROOT" --wan "$WAN_ROOT" \
  --devices 2 --steps 2 --limit 4 --output output/short.safetensors
python -m panshot.generate --demo --wan "$WAN_ROOT" --adapter output/short.safetensors \
  --steps 1 --output output/reload
```

Check for finite loss and an 81-frame `output/reload/demo.mp4`. One denoising step tests the pipeline only.

## Single node

Finish [caching all training clips](data.md#cache-training-features) first. Choose either this command or the multi-node version below.

```bash
python -m panshot.train --data-root "$DATA_ROOT" --wan "$WAN_ROOT" \
  --devices 8 --steps 10000 --output output/adapter.safetensors
```

## Multiple nodes

Use two nodes with four GPUs each to keep the same global batch of eight. Lightning uses DDP and a distributed sampler. Activate the same environment on both nodes, export `WAN_ROOT`, `DATA_ROOT` and `PYTHONPATH`, and use the same shared directories. Set `MASTER_ADDR` to the reachable hostname of node zero, `MASTER_PORT` to a shared free port and `NODE_RANK` to 0 or 1. Run once per node.

```bash
torchrun --nnodes 2 --nproc-per-node 4 --node-rank "$NODE_RANK" \
  --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" -m panshot.train \
  --num-nodes 2 --devices 4 --data-root "$DATA_ROOT" --wan "$WAN_ROOT" \
  --steps 10000 --output output/adapter.safetensors
```

## Use the adapter

Rank zero exports the camera projections for all 30 blocks (240 tensors). The file contains only adapter parameters. It cannot resume the optimizer. Use it together with the base model for [generation and scoring](evaluation.md).

```bash
export ADAPTER="$PWD/output/adapter.safetensors"
python -m panshot.generate --demo --wan "$WAN_ROOT" --adapter "$ADAPTER" --output output/preview
```

To apply the adapter in Python, use `load_pipeline` and `load_adapter` from [`panshot.pipeline`](../panshot/pipeline.py). The loader checks every key and shape before copying weights.

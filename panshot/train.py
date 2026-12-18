"""Train a MeRoPE camera adapter on cached PanShot clips."""

import argparse
import os
from pathlib import Path

import lightning as pl
from safetensors.torch import save_file
from torch.utils.data import DataLoader

from panshot.cli import positive
from panshot.data import make_dataset
from panshot.pipeline import TrainModule, adapter_state, load_pipeline


def train(args):
    pl.seed_everything(args.seed, workers=True)
    world = args.devices * args.num_nodes
    if args.steps == 10_000 and (world != 8 or args.limit is not None):
        raise ValueError("The paper recipe uses eight GPUs and all 24,000 training clips")
    if args.num_nodes > 1 and "LOCAL_RANK" not in os.environ:
        raise ValueError("Launch multi-node training with torchrun on each node")
    if "LOCAL_WORLD_SIZE" in os.environ and args.devices != int(os.environ["LOCAL_WORLD_SIZE"]):
        raise ValueError("--devices must match torchrun --nproc-per-node")
    if "WORLD_SIZE" in os.environ and world != int(os.environ["WORLD_SIZE"]):
        raise ValueError("--num-nodes times --devices must equal the torchrun world size")
    data = make_dataset(args.data_root, "train", cached=True, limit=args.limit)
    loader = DataLoader(data, batch_size=1, shuffle=True, num_workers=args.workers)
    model = TrainModule(load_pipeline(args.wan))
    trainer = pl.Trainer(
        accelerator="gpu", devices=args.devices, num_nodes=args.num_nodes,
        strategy="ddp" if world > 1 else "auto",
        precision="bf16-mixed",
        max_steps=args.steps, limit_train_batches=min(1000, (len(data) + world - 1) // world),
        logger=False, enable_checkpointing=False, num_sanity_val_steps=0,
    )
    trainer.fit(model, train_dataloaders=loader)
    if trainer.is_global_zero:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save_file({key: value.cpu().contiguous() for key, value in adapter_state(model.pipe).items()}, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--limit", type=positive, help="Use the first N training clips for a short check")
    parser.add_argument("--num-nodes", type=positive, default=1)
    parser.add_argument("--devices", type=positive, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--steps", type=positive, default=10_000)
    train(parser.parse_args())

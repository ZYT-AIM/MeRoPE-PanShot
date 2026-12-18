"""Generate a demo or PanShot videos with a trained camera adapter."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from panshot import FPS, FRAMES
from panshot.cli import positive, shard
from panshot.data import make_dataset
from panshot.pipeline import TrainModule, load_adapter, load_pipeline


def write_video(frames, output):
    import imageio.v2 as imageio
    import numpy as np

    with imageio.get_writer(
        output, fps=FPS, codec="libx264", pixelformat="yuv420p", quality=8,
        macro_block_size=1,
        output_params=["-profile:v", "baseline", "-bf", "0", "-movflags", "+faststart"],
    ) as writer:
        for frame in frames:
            writer.append_data(np.asarray(frame.convert("RGB")))


def demo_clip():
    """Move forward half a near-depth unit with a fixed pinhole lens."""
    pose = torch.eye(4)[:3].repeat(FRAMES, 1, 1)
    pose[:, 2, 3] = torch.linspace(0, 0.5, FRAMES)
    return dict(video_id="demo", pose=pose, x_fov=90., xi=0.,
                caption="A sunlit forest path lined with tall pine trees and ferns.")


@torch.inference_mode()
def generate(args):
    data = [demo_clip()] if args.demo else make_dataset(args.data_root, "test", limit=args.limit)
    work = shard(args.device)
    if work.start >= len(data):
        return
    data = torch.utils.data.Subset(data, range(len(data))[work])
    pipe = load_pipeline(args.wan)
    load_adapter(pipe, args.adapter)
    model = TrainModule(pipe, inference_steps=args.steps).eval().to(args.device)
    model.setup("predict")
    args.output.mkdir(parents=True, exist_ok=True)
    for batch in DataLoader(data, batch_size=1, num_workers=0):
        name = batch["video_id"][0]
        frames = model(batch, seed=args.seed)
        write_video(frames, args.output / f"{name}.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-root", type=Path)
    source.add_argument("--demo", action="store_true", help="Use a synthetic camera without PanShot data")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=positive, default=50)
    parser.add_argument("--limit", type=positive)
    generate(parser.parse_args())

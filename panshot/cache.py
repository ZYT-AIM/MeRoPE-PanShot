"""Cache Wan latents and text embeddings for PanShot training."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from panshot.cli import positive, shard
from panshot.data import make_dataset
from panshot.pipeline import load_pipeline


@torch.inference_mode()
def cache(args):
    data = make_dataset(args.data_root, "train", limit=args.limit)
    data.load_keys = ["video"]
    data.cache_folder.mkdir(exist_ok=True, parents=True)
    pending = [m for m in data.metas[shard()]
               if not (data.cache_folder / (m["video_id"] + ".pth")).exists()]
    if not pending:
        return
    data.metas = pending
    pipe = load_pipeline(args.wan, cache_only=True).to("cuda")
    for index, batch in enumerate(DataLoader(data, batch_size=1, num_workers=0)):
        name = batch["video_id"][0]
        if name != pending[index]["video_id"]:
            raise ValueError("UCPE substituted an unreadable clip. Check the video archive.")
        video = batch["video"].to("cuda", torch.bfloat16)
        z = pipe.vae.encode(video, device="cuda", tiled=False)
        prompt = pipe.prompter.encode_prompt(batch["caption"][0], device="cuda")
        dest = data.cache_folder / f"{name}.pth"
        temp = dest.with_suffix(".tmp")
        torch.save({"input_latents": z[0].cpu(), "context": prompt[0].cpu()}, temp)
        temp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wan", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--limit", type=positive, help="Use the first N training clips for a short check")
    cache(parser.parse_args())

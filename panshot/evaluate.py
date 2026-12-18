"""Recover camera poses and score generated PanShot videos."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from panshot import FPS, FRAMES
from panshot.cli import positive, shard
from panshot.data import make_dataset


def pose_metrics(target, prediction):
    """Per-clip metrics for paired [T,3,4] or [T,4,4] camera-to-world poses."""
    if not np.isfinite(target).all() or not np.isfinite(prediction).all():
        raise ValueError("Expected finite camera-to-world trajectories")
    target, prediction = target.astype(np.float64), prediction.astype(np.float64)
    gt_rotation = target[0, :3, :3].T @ target[:, :3, :3]
    gt_position = (target[:, :3, 3] - target[0, :3, 3]) @ target[0, :3, :3]
    est_rotation = prediction[0, :3, :3].T @ prediction[:, :3, :3]
    est_position = (prediction[:, :3, 3] - prediction[0, :3, 3]) @ prediction[0, :3, :3]
    denominator = np.square(est_position).sum()
    scale = max(0.0, (gt_position * est_position).sum() / denominator) if denominator > 1e-12 else 0.0
    normalizer = np.linalg.norm(gt_position, axis=-1).max() + 1e-9
    displacement = (gt_position - scale * est_position) / normalizer
    rotation_error = (np.einsum("tij,tij->t", gt_rotation, est_rotation) - 1.0) / 2.0
    rotation_squared = np.square(gt_rotation - est_rotation).sum(axis=(1, 2))
    position_squared = np.square(displacement).sum(axis=-1)
    return {
        "RotErr": float(np.arccos(np.clip(rotation_error, -1.0, 1.0)).sum()),
        "TransErr": float(np.sqrt(position_squared).sum()),
        "CamMC": float(np.sqrt(rotation_squared + position_squared).sum()),
    }


def rectify(video, x_fov, xi):
    """Apply the centered pinhole crop from UCPE's evaluation."""
    from src.camera_control import project_ucm_points_fov, ucm_unproject_grid_fov

    height, width = video.shape[-2:]
    device = video.device
    source_rays = ucm_unproject_grid_fov(x_fov, xi, height, width, device=device)
    center_column = source_rays[:, width // 2]
    half_vertical = torch.atan2(center_column[:, 1].abs(), center_column[:, 2].clamp_min(1e-8)).max()
    half_horizontal = torch.deg2rad(torch.tensor(min(x_fov, 100.0) / 2, device=device))
    focal = torch.maximum((width / 2) / half_horizontal.tan(), (height / 2) / (half_vertical * 0.98).tan())
    y, x = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
    x = (x - (width - 1) / 2) / focal
    y = (y - (height - 1) / 2) / focal
    u, v = project_ucm_points_fov(x, y, torch.ones_like(x), x_fov, xi, height, width)
    grid = torch.stack((2 * u / (width - 1) - 1, 2 * v / (height - 1) - 1), dim=-1)
    return F.grid_sample(video, grid.expand(len(video), -1, -1, -1), align_corners=False).clamp(0, 1)


def load_pose_model(weights, device):
    from vggt_omega.models import VGGTOmega

    model = VGGTOmega(enable_depth=False, autocast=device.type == "cuda")
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict({key: value for key, value in state.items() if not key.startswith("dense_head.")})
    return model.to(device).eval()


@torch.inference_mode()
def estimate_poses(path, x_fov, xi, model, device):
    from decord import VideoReader, cpu
    from PIL import Image
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera

    reader = VideoReader(str(path), ctx=cpu(0), num_threads=1)
    if len(reader) != FRAMES:
        raise ValueError(f"{path.name} has {len(reader)} frames. Expected {FRAMES}.")
    decoded = reader.get_batch(range(FRAMES)).asnumpy()
    normalized = decoded.astype(np.float32) / 255 * 2 - 1
    video = (torch.from_numpy(normalized).permute(0, 3, 1, 2).to(device) + 1) / 2
    rectified = (rectify(video, x_fov, xi) * 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    with TemporaryDirectory(prefix="panshot-frames-") as folder:
        # UCPE's rectification protocol presents a decoded CRF-16 video to pose recovery.
        rectified_path = Path(folder) / "rectified.mkv"
        height, width = rectified.shape[1:3]
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{width}x{height}", "-r", str(FPS), "-i", "pipe:0",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "slow",
             str(rectified_path)],
            input=rectified.tobytes(), check=True,
        )
        reader = VideoReader(str(rectified_path), ctx=cpu(0), num_threads=1)
        images_rgb = reader.get_batch(range(FRAMES)).asnumpy()
        frame_paths = []
        for i, frame in enumerate(images_rgb):
            file = Path(folder) / f"{i:03d}.png"
            Image.fromarray(frame).save(file)
            frame_paths.append(str(file))
        images = load_and_preprocess_images(frame_paths, image_resolution=512).to(device)
    output = model(images)
    w2c, _ = encoding_to_camera(output["pose_enc"], images.shape[-2:])
    rotation = w2c[0, :, :3, :3].transpose(-1, -2)
    position = -rotation @ w2c[0, :, :3, 3:]
    return torch.cat((rotation, position), dim=-1).cpu().numpy()


def merge(data, output, world):
    expected = [item["video_id"] for item in data.metas]
    rows = {}
    for rank in range(world):
        part = json.loads(output.with_suffix(f".part-{rank}.json").read_text())
        if set(part) != set(expected[rank::world]):
            raise ValueError(f"Incorrect PanShot clip IDs for worker {rank}")
        rows.update(part)
    return {name: rows[name] for name in expected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--videos", type=Path)
    parser.add_argument("--aggregate", type=positive, metavar="WORLD")
    parser.add_argument("--omega", type=Path, help="Local VGGT-Omega-1B-512 weights")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=positive)
    args = parser.parse_args()
    data = make_dataset(args.data_root, "test", limit=args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.aggregate:
        rows = merge(data, args.output, args.aggregate)
    elif not args.videos or not args.omega:
        parser.error("Provide --videos and --omega for scoring")
    else:
        work = shard(args.device)
        rows = score(data, args, work)
        if work.step > 1:
            path = args.output.with_suffix(f".part-{work.start}.json")
            path.write_text(json.dumps(rows, allow_nan=False))
            return
    average = {key: float(np.mean([row[key] for row in rows.values()])) for key in next(iter(rows.values()))}
    args.output.write_text(json.dumps({"clips": len(rows), "mean": average, "per_clip": rows}, indent=2, allow_nan=False) + "\n")
    print(json.dumps(average))


def score(data, args, work):
    device = torch.device(args.device)
    model = load_pose_model(args.omega, device)
    rows = {}
    for index in range(len(data))[work]:
        clip = data[index]
        name = clip["video_id"]
        path = args.videos / f"{name}.mp4"
        prediction = estimate_poses(path, clip["x_fov"], clip["xi"], model, device)
        rows[name] = pose_metrics(clip["pose"][:FRAMES, :3], prediction)
    return rows


if __name__ == "__main__":
    main()

"""Select PanShot training and test clips using UCPE metadata."""

import argparse
import json

from src.dataset import PanShotDataset

from panshot import MODEL_ID, TEST_CLIPS, TRAIN_CLIPS


def make_dataset(root, split, *, cached=False, limit=None):
    args = argparse.Namespace(data_root=root, model_id=MODEL_ID, zero_first_yaw=True)
    ids = None
    rotation_file = root / "PanShot" / "max_rotation-test.json"
    if split == "test" and (limit is None or rotation_file.is_file()):
        rotations = json.loads(rotation_file.read_text())
        ids = sorted(rotations, key=rotations.__getitem__)[: int(len(rotations) * 0.8)]
        if limit is None and len(ids) != TEST_CLIPS:
            raise ValueError(f"Expected {TEST_CLIPS} clips after jitter filtering, got {len(ids)}")
    data = PanShotDataset(args, split, load_keys=["pose"], video_ids=ids)
    if not data.metas:
        raise ValueError(f"No usable {split} clips. Check PanShot metadata.")
    if split == "train":
        count = limit or TRAIN_CLIPS
        data.metas = data.metas[:count]
        if count > TRAIN_CLIPS or len({entry["video_id"] for entry in data.metas}) != count:
            raise ValueError(f"Expected {count} unique training clips within the first {TRAIN_CLIPS}")
    if cached:
        expected = {entry["video_id"] for entry in data.metas}
        available = {path.stem for path in data.cache_folder.glob("*.pth")}
        if not expected <= available:
            raise ValueError(f"Run cache first. Missing {len(expected - available)} training clips.")
        data.load_keys.append("cache")
    if ids is not None and limit is None:
        clip_ids = [entry["video_id"] for entry in data.metas]
        if len(clip_ids) != len(ids) or set(clip_ids) != set(ids):
            raise ValueError("PanShot test metadata must match the jitter-filtered IDs exactly")
    if limit is not None:
        if len(data.metas) < limit:
            raise ValueError(f"Requested {limit} clips, found {len(data.metas)}")
        data.metas = data.metas[:limit]
    return data

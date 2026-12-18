"""Command-line validation and torchrun sharding."""

import argparse
import os

import torch


def positive(value):
    integer = int(value)
    if integer < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return integer


def shard(device="cuda"):
    """Return the global order of this worker's clips as a slice."""
    if "LOCAL_RANK" in os.environ and torch.device(device).type == "cuda":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    return slice(int(os.getenv("RANK", 0)), None, int(os.getenv("WORLD_SIZE", 1)))

"""MeRoPE camera conditioning and adapter weights for the UCPE pipeline."""

import lightning as pl
import torch
from diffsynth.pipelines.wan_video_panshot import (
    ModelConfig,
    WanVideoPipeline,
    WanVideoUnit_UCPECameraControl,
)
from safetensors.torch import load_file
from src.camera_control import ucm_unproject_grid_fov
from src.main import PanShotTrainModule

from merope import MeRoPE
from panshot import FRAMES, HEIGHT, WIDTH


class CameraAttention(MeRoPE):
    adaptation_method = "parallel"

    def __init__(self):
        super().__init__(1536, 1, grid_channels=(0, 48, 48), max_period=(8., 8., 8.),
                         layout="split", geometry_dtype=torch.float64)


class CameraCondition(WanVideoUnit_UCPECameraControl):
    @torch.no_grad()
    def process(self, pipe, height, width, camera_control_panshot):
        if camera_control_panshot is None:
            return {}
        camera = pipe.dit.blocks[0].cam_self_attn
        device = camera.q.weight.device
        pose = camera_control_panshot["pose"][:, ::4].to(device=device, dtype=torch.float32)
        c2w = torch.eye(4, device=device).expand(*pose.shape[:2], 4, 4).clone()
        c2w[..., :3, :] = pose[..., :3, :]
        stride = 2 * pipe.vae.upsampling_factor
        rays = ucm_unproject_grid_fov(
            x_fov=camera_control_panshot["x_fov"].to(device=device, dtype=torch.float32),
            xi=camera_control_panshot["xi"].to(device=device, dtype=torch.float32),
            height=height // stride,
            width=width // stride,
            device=device,
        )
        return {"control_camera_dit_input": camera.geometry(c2w, rays)}


def load_pipeline(model_dir, *, cache_only=False):
    files = [model_dir / "models_t5_umt5-xxl-enc-bf16.pth", model_dir / "Wan2.1_VAE.pth"]
    dit_files = sorted(model_dir.glob("diffusion_pytorch_model*.safetensors"))
    tokenizer = model_dir / "google" / "umt5-xxl"
    for path in [*files, tokenizer]:
        if not path.exists():
            raise FileNotFoundError(path)
    configs = [ModelConfig(path=str(path)) for path in files]
    if not cache_only:
        if not dit_files:
            raise FileNotFoundError(f"No Wan DiT safetensors in {model_dir}")
        shards = [str(path) for path in dit_files]
        configs.append(ModelConfig(path=shards if len(shards) > 1 else shards[0]))
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cpu",
        model_configs=configs,
        tokenizer_config=ModelConfig(path=str(tokenizer)),
    )
    if cache_only:
        return pipe.eval()
    if len(pipe.dit.blocks) != 30 or pipe.vae.upsampling_factor != 8:
        raise ValueError("Expected the original Wan2.1 T2V-1.3B backbone")
    pipe.requires_grad_(False)
    for block in pipe.dit.blocks:
        block.cam_self_attn = CameraAttention().to(dtype=pipe.torch_dtype)
    pipe.units = [
        CameraCondition() if isinstance(unit, WanVideoUnit_UCPECameraControl) else unit
        for unit in pipe.units
    ]
    if sum(isinstance(unit, CameraCondition) for unit in pipe.units) != 1:
        raise RuntimeError("UCPE camera unit is missing or duplicated")
    return pipe


def adapter_state(pipe):
    return {
        f"blocks.{i}.cam_self_attn.{key}": tensor
        for i, block in enumerate(pipe.dit.blocks)
        for key, tensor in block.cam_self_attn.state_dict().items()
    }


def load_adapter(pipe, path):
    saved = load_file(path, device="cpu")
    expected = adapter_state(pipe)
    if saved.keys() != expected.keys():
        raise ValueError(f"Adapter keys differ. Missing: {sorted(expected.keys() - saved.keys())}. "
                         f"Unexpected: {sorted(saved.keys() - expected.keys())}.")
    if any(saved[key].shape != expected[key].shape for key in expected):
        raise ValueError("Adapter tensor shapes do not match Wan2.1 T2V-1.3B")
    with torch.no_grad():
        for key, tensor in expected.items():
            tensor.copy_(saved[key])


class TrainModule(PanShotTrainModule):
    def __init__(self, pipe, inference_steps=50):
        pl.LightningModule.__init__(self)
        self.pipe = pipe
        self.save_hyperparameters({
            "height": HEIGHT,
            "width": WIDTH,
            "num_frames": FRAMES,
            "num_inference_steps": inference_steps,
            "tiled": False,
            "learning_rate": 1e-4,
            "use_gradient_checkpointing": True,
            "use_gradient_checkpointing_offload": False,
            "ti2v_input_image_prob": 0.0,
        })

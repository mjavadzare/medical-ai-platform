"""Cache frozen timm features for the exact Grouped v2 shortcut views."""

import argparse
from time import perf_counter

import cv2
import torch

from modules.diabetic_retinopathy.inference.preprocessing import checkpoint_digest
from modules.diabetic_retinopathy.training.frame_features import (
    PREPROCESSING,
    VIEWS,
    WORK,
    extract,
    identity,
    load_view,
    partitions,
)

CACHE = WORK / "foundation"
TIMM = "1.0.32"
MODELS = {
    "convnextv2": {
        "model": "convnextv2_atto.fcmae_ft_in1k",
        "revision": "2de59190576d00653aabde4bcd4af7525a93ad1b",
        "weights": "6389c2f5a427b01a922e66e6d352c707424cccb62390c6936bc612e3d10b7ebb",
        "width": 320,
        "prefix": 0,
    },
    "dinov3": {
        "model": "vit_small_patch16_dinov3.lvd1689m",
        "revision": "3bf4720a82ec2066db88137180ff1f83a675cef0",
        "weights": "2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040",
        "width": 384,
        "prefix": 5,
    },
    "dinov2": {
        "model": "vit_small_patch14_dinov2.lvd142m",
        "revision": "4610ca143709d58a633b6397a74412c2c3842454",
        "weights": "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081",
        "width": 384,
        "prefix": 1,
    },
}


def read_tokens(tokens, prefix):
    if tokens.ndim != 3 or prefix < 1 or tokens.size(1) <= prefix:
        raise ValueError("Missing class or patch tokens")
    return torch.cat((tokens[:, 0], tokens[:, prefix:].mean(1)), dim=1)


class Encoder(torch.nn.Module):
    def __init__(self, name, download=False):
        super().__init__()
        import timm

        cfg = MODELS[name]
        if timm.__version__ != TIMM:
            raise ValueError(
                "Use requirements-foundation.txt for the pinned timm version"
            )
        path = CACHE / f"{name}.safetensors"
        if not path.exists() and download:
            CACHE.mkdir(exist_ok=True, parents=True)
            url = f"https://huggingface.co/timm/{cfg['model']}/resolve/{cfg['revision']}/model.safetensors"
            torch.hub.download_url_to_file(url, str(path), hash_prefix=cfg["weights"])
        if checkpoint_digest(path) != cfg["weights"]:
            raise ValueError("Unexpected encoder weights")
        self.prefix = cfg["prefix"]
        self.model = timm.create_model(
            cfg["model"],
            pretrained=True,
            pretrained_cfg_overlay={"file": str(path)},
            num_classes=0,
            **({"img_size": 224} if self.prefix else {}),
        )
        if (
            self.model.num_features != cfg["width"]
            or getattr(self.model, "num_prefix_tokens", 0) != self.prefix
            or any(
                list(self.model.pretrained_cfg[k]) != PREPROCESSING[k]
                for k in ("mean", "std")
            )
        ):
            raise ValueError("Encoder geometry or normalization mismatch")
        if not self.prefix:
            self.model.to(memory_format=torch.channels_last)
        self.requires_grad_(False).eval()

    def forward(self, x):
        if not self.prefix:
            return self.model(x)
        return read_tokens(self.model.forward_features(x), self.prefix)


def feature_key(name, rows, split, view, digest):
    return {
        **identity(rows, split, view, digest),
        **MODELS[name],
        "timm": TIMM,
        "readout": "cls+patch_mean" if MODELS[name]["prefix"] else "pooled",
    }


def load_features(name, rows, split, view, digest):
    key = feature_key(name, rows, split, view, digest)
    data = torch.load(
        CACHE / f"{name}_{split}_{view}.pt", map_location="cpu", weights_only=True
    )
    width = key["width"] * (2 if key["prefix"] else 1)
    if (
        data["key"] != key
        or data["x"].shape != (len(rows), width)
        or data["x"].dtype != torch.float32
        or not torch.isfinite(data["x"]).all()
    ):
        raise ValueError(f"Stale features for {name}/{split}/{view}")
    return data


def build(name, download=False):
    frames, digest = partitions()
    model = Encoder(name, download)
    for split, views in VIEWS.items():
        rows = frames[split]
        for view in views:
            path = CACHE / f"{name}_{split}_{view}.pt"
            if not path.exists():
                start = perf_counter()
                result = extract(model, rows, split, view, digest)
                result["key"] = feature_key(name, rows, split, view, digest)
                temp = path.with_suffix(".tmp")
                torch.save(result, temp)
                temp.replace(path)
                print(
                    name,
                    split,
                    view,
                    round(perf_counter() - start, 1),
                    "seconds",
                    flush=True,
                )
            data = load_features(name, rows, split, view, digest)
            prior = load_view(rows, split, view, digest)
            if any(not torch.equal(data[k], prior[k]) for k in ("width", "eligible")):
                raise ValueError("Views differ from ResNet50 inputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", nargs="+", choices=tuple(MODELS), default=list(MODELS)
    )
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    for model_name in args.models:
        build(model_name, args.download)

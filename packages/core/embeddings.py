from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np


def l2_normalize(vector: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return a float32 unit vector suitable for cosine search via dot product."""

    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm < eps:
        raise ValueError("Cannot normalize a near-zero embedding vector.")
    return arr / norm


class EmbeddingEncoder(ABC):
    """Image embedding interface.

    Implementations accept an RGB uint8 image with shape (H, W, 3), or any
    numeric array that can be converted to that shape by the caller.
    """

    dim: int

    @abstractmethod
    def encode_image(self, image: np.ndarray) -> np.ndarray:
        """Encode one image into a L2-normalized 1D float32 vector."""


class ColorHistogramEncoder(EmbeddingEncoder):
    """Small deterministic encoder for tests and no-download demos.

    This is not the production model. It gives stable embeddings for synthetic
    or simple color-dominant object crops, which keeps Milestone 1 tests clear
    without requiring OpenCLIP model downloads.
    """

    def __init__(self, bins_per_channel: int = 8) -> None:
        if bins_per_channel < 2:
            raise ValueError("bins_per_channel must be >= 2.")
        self.bins_per_channel = bins_per_channel
        self.dim = bins_per_channel * 3

    def encode_image(self, image: np.ndarray) -> np.ndarray:
        arr = _ensure_rgb_array(image)
        features: list[np.ndarray] = []
        for channel in range(3):
            hist, _ = np.histogram(
                arr[:, :, channel],
                bins=self.bins_per_channel,
                range=(0, 256),
                density=False,
            )
            features.append(hist.astype(np.float32))
        return l2_normalize(np.concatenate(features))


class OpenClipEmbeddingEncoder(EmbeddingEncoder):
    """SigLIP/OpenCLIP image encoder.

    The heavy imports are intentionally lazy so the rest of Milestone 1 can be
    tested without torch/open_clip installed.
    """

    def __init__(
        self,
        model_name: str = "ViT-B-16-SigLIP",
        pretrained: str = "webli",
        device: str | None = None,
        precision: str = "fp32",
    ) -> None:
        import torch
        import open_clip

        self._torch = torch
        self._open_clip = open_clip
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.pretrained = pretrained
        self.precision = precision
        try:
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                model_name,
                pretrained=pretrained,
                device=self.device,
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to initialize OpenCLIP encoder. Verify that torch, "
                "open-clip-torch, Pillow, and the requested model weights are available. "
                f"Requested model={model_name!r}, pretrained={pretrained!r}, "
                f"device={self.device!r}."
            ) from exc
        self.model.eval()
        self.dim = self._infer_output_dim()
        if self.dim <= 0:
            raise RuntimeError(
                f"Could not determine embedding dimension for OpenCLIP model {model_name!r}."
            )

    def encode_image(self, image: np.ndarray) -> np.ndarray:
        from PIL import Image

        arr = _ensure_rgb_array(image)
        pil_image = Image.fromarray(arr, mode="RGB")
        tensor = self.preprocess(pil_image).unsqueeze(0).to(self.device)
        with self._torch.no_grad():
            if self.device == "cuda" and self.precision in {"fp16", "amp"}:
                with self._torch.autocast("cuda"):
                    features = self.model.encode_image(tensor)
            else:
                features = self.model.encode_image(tensor)
        vector = features.detach().cpu().numpy()[0]
        return l2_normalize(vector)

    def _infer_output_dim(self) -> int:
        """Infer OpenCLIP image embedding width across model variants."""

        for owner, attr in ((self.model.visual, "output_dim"), (self.model, "embed_dim")):
            value = getattr(owner, attr, None)
            if isinstance(value, int) and value > 0:
                return value

        from PIL import Image

        dummy = Image.new("RGB", (224, 224), color=(128, 128, 128))
        tensor = self.preprocess(dummy).unsqueeze(0).to(self.device)
        with self._torch.no_grad():
            features = self.model.encode_image(tensor)
        if features.ndim != 2:
            raise RuntimeError(
                f"Expected OpenCLIP image features with shape (batch, dim), got {tuple(features.shape)}."
            )
        return int(features.shape[-1])


def build_encoder(kind: str, **kwargs: Any) -> EmbeddingEncoder:
    if kind == "histogram":
        return ColorHistogramEncoder(**kwargs)
    if kind == "openclip":
        return OpenClipEmbeddingEncoder(**kwargs)
    raise ValueError(f"Unknown encoder kind: {kind}")


def _ensure_rgb_array(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected image shape (H, W, 3), got {arr.shape}.")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def encode_image_file(encoder: EmbeddingEncoder, path: str | Path) -> np.ndarray:
    from packages.core.image_io import load_image

    return encoder.encode_image(load_image(path))

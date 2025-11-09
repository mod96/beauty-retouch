"""Optional super-resolution support for restoring original resolution."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

from PIL import Image

import torch

try:  # pragma: no cover - optional dependency path
    from diffusers import LDMSuperResolutionPipeline
except ImportError:  # pragma: no cover
    LDMSuperResolutionPipeline = None  # type: ignore

logger = logging.getLogger(__name__)


@dataclass
class SuperResolutionRuntimeConfig:
    use_super_resolution: bool
    super_resolution_model_id: str
    super_resolution_steps: int
    super_resolution_eta: float
    super_resolution_scale: int
    upscale_filter: str


class UpScaler:
    """Handles optional diffusion-based super-resolution and fallback resize."""

    def __init__(self, config: SuperResolutionRuntimeConfig):
        self.config = config
        self.pipeline: Optional[LDMSuperResolutionPipeline] = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._enabled = bool(
            self.config.use_super_resolution and LDMSuperResolutionPipeline is not None
        )
        if self.config.use_super_resolution and LDMSuperResolutionPipeline is None:
            logger.warning(
                "Super-resolution requested but LDMSuperResolutionPipeline is unavailable. "
                "Falling back to standard resizing."
            )

    def restore(self, image: Image.Image, target_size: Tuple[int, int]) -> Image.Image:
        """Restore image to the target size, optionally using super-resolution."""
        if image.size == target_size:
            return image

        if not self._enabled:
            return self._pil_resize(image, target_size, self.config.upscale_filter)

        try:
            sr_image = self._apply_super_resolution(image, target_size)
            if sr_image.size != target_size:
                sr_image = self._pil_resize(sr_image, target_size, self.config.upscale_filter)
            return sr_image
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(
                "Super-resolution failed (%s). Falling back to standard resize.", exc
            )
            return self._pil_resize(image, target_size, self.config.upscale_filter)

    def _apply_super_resolution(
        self,
        image: Image.Image,
        target_size: Tuple[int, int],
    ) -> Image.Image:
        pipeline = self._get_pipeline()
        if pipeline is None:
            raise RuntimeError("Super-resolution pipeline unavailable.")

        scale = max(1, int(self.config.super_resolution_scale))
        target_w, target_h = target_size
        sr_needed = target_w > image.width + 8 or target_h > image.height + 8
        if not sr_needed:
            return image

        guided_w = max(32, target_w // scale)
        guided_h = max(32, target_h // scale)
        low_res = image.resize((guided_w, guided_h), Image.BICUBIC)

        logger.debug(
            "Running super-resolution from %sx%s -> scale %dx -> target %sx%s",
            low_res.width,
            low_res.height,
            scale,
            target_w,
            target_h,
        )

        with torch.autocast(self.device.type):
            result = pipeline(
                low_res,
                num_inference_steps=self.config.super_resolution_steps,
                eta=self.config.super_resolution_eta,
            ).images[0]
        return result

    def _get_pipeline(self) -> Optional[LDMSuperResolutionPipeline]:
        if self.pipeline is not None:
            return self.pipeline
        if not self._enabled:
            return None

        logger.info(
            "Loading super-resolution pipeline '%s' on %s...",
            self.config.super_resolution_model_id,
            self.device,
        )
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.pipeline = LDMSuperResolutionPipeline.from_pretrained(
            self.config.super_resolution_model_id,
            torch_dtype=dtype,
        )
        self.pipeline = self.pipeline.to(self.device)
        return self.pipeline

    @staticmethod
    def _pil_resize(image: Image.Image, size: Tuple[int, int], filter_name: str) -> Image.Image:
        lookup = {
            "nearest": Image.NEAREST,
            "bilinear": Image.BILINEAR,
            "bicubic": Image.BICUBIC,
            "lanczos": Image.LANCZOS,
        }
        resample = lookup.get(filter_name.lower(), Image.LANCZOS)
        return image.resize(size, resample=resample)

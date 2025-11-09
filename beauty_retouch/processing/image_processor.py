"""
Image processing and inference module for beauty portrait retouching.
"""

import hashlib
import inspect
import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from diffusers import QwenImageEditPipeline
from diffusers.utils import load_image
from PIL import Image

from ..config.settings import Settings
from ..utils.file_utils import FileUtils
from ..utils.memory import MemoryManager
from .post_processor import PostProcessor
from .pre_processor import PreProcessor

logger = logging.getLogger(__name__)


class ImageProcessor:
    """Handles image processing and inference for beauty retouching."""
    
    def __init__(self, pipeline: Optional[QwenImageEditPipeline], settings: Settings):
        """
        Initialize ImageProcessor.
        
        Args:
            pipeline: Loaded QwenImageEditPipeline
            settings: Configuration settings
        """
        self.pipeline = pipeline
        self.settings = settings
        self.pre_processor = PreProcessor(settings.preprocessing)
        self.post_processor = PostProcessor(settings.postprocessing)
        self._pipeline_parameters = self._introspect_pipeline_parameters()
        self._preview_only = getattr(
            self.settings.processing, "preview_preprocessed_only", False
        )
        
        logger.info("ImageProcessor initialized")

    def _introspect_pipeline_parameters(self) -> List[str]:
        """Introspect supported keyword arguments for the diffusion pipeline."""
        if self.pipeline is None:
            logger.debug("Pipeline unavailable (preview-only mode); skipping signature introspection.")
            return []
        try:
            signature = inspect.signature(self.pipeline.__call__)
            return list(signature.parameters.keys())
        except (TypeError, ValueError):
            logger.debug("Unable to introspect pipeline signature; using defaults.")
            return []
    
    def process_images(self) -> List[Tuple[str, bool, Optional[str]]]:
        """
        Process all images in the input directory.
        
        Returns:
            List of tuples (filename, success, error_message)
        """
        # Find all images
        image_files = FileUtils.find_images(
            self.settings.processing.input_dir,
            self.settings.processing.supported_extensions
        )
        
        if not image_files:
            logger.warning("No images found to process")
            return []
        
        logger.info(f"Processing {len(image_files)} images...")
        if self._preview_only:
            logger.info(
                "Preview-only mode enabled: skipping diffusion/post steps and exporting "
                "deterministic pre-processed images."
            )
        else:
            logger.info(f"Using prompt: {self.settings.prompts.beauty_prompt}")
        
        results = []
        
        for i, image_path in enumerate(image_files):
            filename = Path(image_path).name
            logger.info(f"Processing image {i+1}/{len(image_files)}: {filename}")
            
            try:
                if self._should_skip(image_path):
                    logger.info(f"⚡ Skipping {filename}: output already exists.")
                    results.append((filename, True, "skipped"))
                    continue

                success, error_msg = self._process_single_image(image_path)
                results.append((filename, success, error_msg))
                
                if success:
                    logger.info(f"✓ Successfully processed {filename}")
                else:
                    logger.error(f"✗ Failed to process {filename}: {error_msg}")
                    
            except Exception as e:
                error_msg = str(e)
                logger.error(f"✗ Unexpected error processing {filename}: {error_msg}")
                results.append((filename, False, error_msg))
        
        return results
    
    def _process_single_image(self, image_path: str) -> Tuple[bool, Optional[str]]:
        """
        Process a single image.
        
        Args:
            image_path: Path to input image
            
        Returns:
            Tuple of (success, error_message)
        """
        try:
            # Load image
            image = load_image(image_path)
            original_size = image.size
            image = self._apply_pre_processing(image)
            self._maybe_save_preprocess_snapshot(image, image_path)
            self._maybe_save_preprocess_snapshot(image, image_path)

            if self._preview_only:
                preview_path = self._save_preview_image(image, image_path)
                logger.info(
                    f"Preview-only mode: saved pre-processed image for {filename} -> {preview_path}"
                )
                return True, None
            
            # Generate enhanced image
            enhanced_image = self._enhance_image(image, image_path=image_path)
            self._maybe_save_diffusion_snapshot(enhanced_image, image_path)
            enhanced_image = self._apply_post_processing(enhanced_image)
            enhanced_image = self._restore_resolution(enhanced_image, original_size)
            
            # Save result
            output_filename, output_path = FileUtils.generate_output_filename(
                image_path,
                self.settings.processing.output_dir,
                self.settings.processing.output_suffix,
                self.settings.processing.output_format
            )
            
            enhanced_image.save(output_path)
            
            return True, None
            
        except torch.OutOfMemoryError as e:
            logger.warning(f"OOM during processing, attempting fallback: {e}")
            return self._process_with_fallback(image_path)
            
        except Exception as e:
            return False, str(e)
    
    def _enhance_image(self, image, image_path: Optional[str] = None):
        """
        Enhance a single image using the pipeline.
        
        Args:
            image: PIL Image to enhance
            
        Returns:
            Enhanced PIL Image
        """
        if self.pipeline is None:
            raise RuntimeError("Diffusion pipeline unavailable (preview-only mode).")
        with MemoryManager.context_manager():
            return self.pipeline(
                **self._build_inference_kwargs(
                    image=image,
                    steps=self.settings.model.num_inference_steps,
                    guidance=self.settings.model.guidance_scale,
                    image_path=image_path,
                )
            ).images[0]
    
    def _process_with_fallback(self, image_path: str) -> Tuple[bool, Optional[str]]:
        """
        Process image with reduced parameters as fallback for OOM.
        
        Args:
            image_path: Path to input image
            
        Returns:
            Tuple of (success, error_message)
        """
        if self.pipeline is None:
            return False, "Diffusion pipeline unavailable (preview-only mode)."
        try:
            logger.info("Trying with reduced parameters...")
            
            # Load image
            image = load_image(image_path)
            original_size = image.size
            image = self._apply_pre_processing(image)
            
            # Clear memory aggressively
            MemoryManager.clear_all_memory()
            
            # Generate with reduced parameters - let pipeline handle device placement
            enhanced_image = self.pipeline(
                **self._build_inference_kwargs(
                    image=image,
                    steps=self.settings.model.fallback_steps,
                    guidance=self.settings.model.fallback_guidance,
                    image_path=image_path,
                )
            ).images[0]
            self._maybe_save_diffusion_snapshot(enhanced_image, image_path, is_fallback=True)
            enhanced_image = self._apply_post_processing(enhanced_image)
            enhanced_image = self._restore_resolution(enhanced_image, original_size)
            
            # Save result
            output_filename, output_path = FileUtils.generate_output_filename(
                image_path,
                self.settings.processing.output_dir,
                self.settings.processing.output_suffix + "_fallback",
                self.settings.processing.output_format
            )
            
            enhanced_image.save(output_path)
            
            return True, None
            
        except Exception as e:
            return False, f"Fallback also failed: {str(e)}"
    
    def process_single_file(self, input_path: str, output_path: Optional[str] = None) -> bool:
        """
        Process a single image file.
        
        Args:
            input_path: Path to input image
            output_path: Optional custom output path
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Load image
            image = load_image(input_path)
            image = self._apply_pre_processing(image)
            self._maybe_save_preprocess_snapshot(image, input_path)
            
            if self._preview_only:
                output_path = self._save_preview_image(image, input_path, output_path)
                logger.info(
                    f"Preview-only mode: saved pre-processed image {input_path} -> {output_path}"
                )
                return True
            
            # Enhance image
            enhanced_image = self._enhance_image(image, image_path=input_path)
            self._maybe_save_diffusion_snapshot(enhanced_image, input_path)
            enhanced_image = self._apply_post_processing(enhanced_image)
            
            # Determine output path
            if output_path is None:
                _, output_path = FileUtils.generate_output_filename(
                    input_path,
                    self.settings.processing.output_dir,
                    self.settings.processing.output_suffix,
                    self.settings.processing.output_format
                )
            
            # Save result
            enhanced_image.save(output_path)
            
            logger.info(f"Successfully processed single image: {input_path} -> {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to process single image {input_path}: {e}")
            return False

    def _build_inference_kwargs(
        self,
        image,
        steps: int,
        guidance: float,
        image_path: Optional[str] = None,
    ):
        """Prepare keyword arguments for the diffusion pipeline call."""
        kwargs = {
            "image": image,
            "prompt": self.settings.prompts.beauty_prompt,
            "negative_prompt": self.settings.prompts.negative_prompt,
            "num_inference_steps": steps,
            "guidance_scale": guidance
        }
        
        if "strength" in self._pipeline_parameters:
            kwargs["strength"] = self.settings.model.edit_strength
        
        if "image_guidance_scale" in self._pipeline_parameters:
            kwargs["image_guidance_scale"] = self.settings.model.image_guidance_scale
        
        generator = self._resolve_generator(image_path)
        if generator is not None:
            kwargs["generator"] = generator
        
        return kwargs

    def _resolve_generator(self, image_path: Optional[str]) -> Optional[torch.Generator]:
        if "generator" not in self._pipeline_parameters:
            return None

        seed: Optional[int] = self.settings.model.generator_seed
        if (
            seed is None
            and getattr(self.settings.model, "deterministic_per_image", False)
            and image_path
        ):
            seed = self._seed_from_path(image_path)

        if seed is None:
            return None

        device = getattr(self.pipeline, "_execution_device", None)
        if device is None:
            device = getattr(self.pipeline, "device", None)
        if isinstance(device, torch.device):
            generator_device = device if device.type != "meta" else torch.device("cpu")
        elif isinstance(device, str):
            generator_device = torch.device(device)
        else:
            generator_device = torch.device("cpu")

        safe_seed = int(seed) & 0x7FFFFFFF
        return torch.Generator(device=generator_device).manual_seed(safe_seed)

    @staticmethod
    def _seed_from_path(path: str) -> int:
        digest = hashlib.sha256(path.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "little")
    
    def _apply_post_processing(self, image):
        """Apply deterministic post-processing refinements if available."""
        if isinstance(self.post_processor, PostProcessor):
            return self.post_processor.apply(image)
        return image

    def _apply_pre_processing(self, image):
        """Apply optional pre-processing before diffusion inference."""
        if isinstance(self.pre_processor, PreProcessor):
            return self.pre_processor.apply(image)
        return image

    def _should_skip(self, image_path: str) -> bool:
        """Detect if output already exists and processing can be skipped."""
        if not getattr(self.settings.processing, "skip_existing_outputs", False):
            return False
        
        if self._preview_only:
            preview_suffix = getattr(
                self.settings.processing, "preview_output_suffix", "_preprocessed_preview"
            )
            _, preview_path = FileUtils.generate_output_filename(
                image_path,
                self.settings.processing.output_dir,
                preview_suffix,
                self.settings.processing.output_format,
            )
            return os.path.exists(preview_path)

        _, output_path = FileUtils.generate_output_filename(
            image_path,
            self.settings.processing.output_dir,
            self.settings.processing.output_suffix,
            self.settings.processing.output_format,
        )
        if os.path.exists(output_path):
            return True

        fallback_suffix = f"{self.settings.processing.output_suffix}_fallback"
        _, fallback_path = FileUtils.generate_output_filename(
            image_path,
            self.settings.processing.output_dir,
            fallback_suffix,
            self.settings.processing.output_format,
        )
        return os.path.exists(fallback_path)

    def _save_preview_image(
        self,
        image,
        source_path: str,
        output_path: Optional[str] = None,
    ) -> str:
        preview_suffix = getattr(
            self.settings.processing, "preview_output_suffix", "_preprocessed_preview"
        )
        if output_path is None:
            _, output_path = FileUtils.generate_output_filename(
                source_path,
                self.settings.processing.output_dir,
                preview_suffix,
                self.settings.processing.output_format,
            )
        FileUtils.safe_create_directory(self.settings.processing.output_dir)
        image.save(output_path)
        logger.debug(f"Saved pre-processed preview to {output_path}")
        return output_path

    def _maybe_save_preprocess_snapshot(self, image, source_path: str):
        if not getattr(self.settings.processing, "save_preprocess_snapshots", False):
            return
        suffix = getattr(self.settings.processing, "preprocess_snapshot_suffix", "_preprocessed")
        self._save_image_snapshot(image, source_path, suffix)

    def _maybe_save_diffusion_snapshot(
        self,
        image,
        source_path: str,
        is_fallback: bool = False,
    ):
        if not getattr(self.settings.processing, "save_diffusion_snapshots", False):
            return
        suffix = getattr(self.settings.processing, "diffusion_snapshot_suffix", "_diffusion")
        if is_fallback:
            suffix = f"{suffix}_fallback"
        self._save_image_snapshot(image, source_path, suffix)

    def _save_image_snapshot(self, image, source_path: str, suffix: str):
        if not suffix:
            return
        _, snapshot_path = FileUtils.generate_output_filename(
            source_path,
            self.settings.processing.output_dir,
            suffix,
            self.settings.processing.output_format,
        )
        FileUtils.safe_create_directory(self.settings.processing.output_dir)
        try:
            image.save(snapshot_path)
            logger.debug("Saved snapshot %s", snapshot_path)
        except Exception as exc:
            logger.warning("Failed to save snapshot %s: %s", snapshot_path, exc)

    def _restore_resolution(
        self,
        image: Image.Image,
        target_size: Tuple[int, int],
    ) -> Image.Image:
        # Traditional resampling disabled—return raw diffusion output.
        return image

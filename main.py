#!/usr/bin/env python3
"""
Beauty Portrait Retouch - Main Entry Point

A modular AI-powered beauty portrait retouching application using Qwen Image Edit models.
"""

import argparse
import sys
from pathlib import Path

# Add the package to the path
sys.path.insert(0, str(Path(__file__).parent))

from PIL import Image

from beauty_retouch.config.settings import Settings
from beauty_retouch.models.loader import ModelLoader
from beauty_retouch.processing.image_processor import ImageProcessor
from beauty_retouch.processing.upscaler import UpScaler, SuperResolutionRuntimeConfig
from beauty_retouch.utils.logging_config import setup_logging, get_logger
from beauty_retouch.utils.memory import MemoryManager


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="AI-powered beauty portrait retouching",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                                    # Process all images in ./input/
  python main.py --input /path/to/images           # Process images in custom directory
  python main.py --single image.jpg               # Process single image
  python main.py --log-level DEBUG                # Enable debug logging
  python main.py --log-file beauty_retouch.log    # Log to file
        """
    )
    
    parser.add_argument(
        "--input", "-i",
        type=str,
        help="Input directory containing images (default: ./input)"
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Output directory for processed images (default: ./outputs)"
    )
    
    parser.add_argument(
        "--single", "-s",
        type=str,
        help="Process a single image file instead of a directory"
    )

    parser.add_argument(
        "--source",
        type=str,
        help="Path to an image file (treated like --single) or directory (treated like --input)"
    )
    
    parser.add_argument(
        "--super-res",
        type=str,
        help="Run super-resolution test on a single image and exit"
    )
    
    parser.add_argument(
        "--super-res-output",
        type=str,
        help="Optional output path for --super-res result"
    )
    
    parser.add_argument(
        "--super-res-scale",
        type=int,
        help="Override super-resolution upscale factor when using --super-res"
    )
    
    parser.add_argument(
        "--model",
        choices=["auto", "base", "meitu"],
        default="auto",
        help="Model to use: auto (detect), base (Qwen base), meitu (MeiTu fine-tuned)"
    )
    
    parser.add_argument(
        "--steps",
        type=int,
        default=40,
        help="Number of inference steps (default: 40)"
    )
    
    parser.add_argument(
        "--guidance",
        type=float,
        default=6.0,
        help="Guidance scale (default: 6.0)"
    )
    
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level (default: INFO)"
    )
    
    parser.add_argument(
        "--log-file",
        type=str,
        help="Log to file instead of console"
    )
    
    parser.add_argument(
        "--version", "-v",
        action="version",
        version="Beauty Portrait Retouch v1.0.0"
    )
    
    parser.add_argument(
        "--preprocess-only",
        action="store_true",
        help="Skip diffusion and only export the deterministic pre-processed image preview"
    )
    
    return parser.parse_args()


def run_super_resolution_test(
    settings: Settings,
    input_path: str,
    output_path: str,
    scale_override: int = None,
    logger=None,
):
    processor_cfg = settings.processing
    scale = scale_override or getattr(processor_cfg, "super_resolution_scale", 4)
    
    sr_config = SuperResolutionRuntimeConfig(
        use_super_resolution=True,
        super_resolution_model_id=getattr(
            processor_cfg,
            "super_resolution_model_id",
            "CompVis/ldm-super-resolution-4x-openimages",
        ),
        super_resolution_steps=getattr(processor_cfg, "super_resolution_steps", 75),
        super_resolution_eta=getattr(processor_cfg, "super_resolution_eta", 1.0),
        super_resolution_scale=scale,
        upscale_filter=getattr(processor_cfg, "upscale_filter", "lanczos"),
    )
    
    upscaler = UpScaler(sr_config)
    
    image_path = Path(input_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Super-resolution input not found: {input_path}")
    
    image = Image.open(image_path).convert("RGB")
    target_size = (image.width * scale, image.height * scale)
    
    if logger:
        logger.info(
            "Running super-resolution on %s (scale %dx, target %s)...",
            image_path,
            scale,
            target_size,
        )
    
    result = upscaler.restore(image, target_size)
    result.save(output_path)
    
    if logger:
        logger.info("Super-resolution complete -> %s", output_path)
    
    return output_path


def main():
    """Main application entry point."""
    args = parse_arguments()
    
    # Setup logging
    setup_logging(level=args.log_level, log_file=args.log_file)
    logger = get_logger(__name__)
    
    logger.info("Starting Beauty Portrait Retouch application")
    
    try:
        # Initialize settings
        settings = Settings()
        
        # Override settings with command line arguments
        if args.input:
            settings.processing.input_dir = args.input
        if args.output:
            settings.processing.output_dir = args.output
        if args.steps:
            settings.model.num_inference_steps = args.steps
        if args.guidance:
            settings.model.guidance_scale = args.guidance
        if args.preprocess_only:
            settings.processing.preview_preprocessed_only = True

        single_target = args.single

        if args.source:
            source_path = Path(args.source)
            if source_path.is_file():
                single_target = str(source_path)
                logger.info(f"--source points to file; running single-image mode on {single_target}")
            elif source_path.is_dir():
                settings.processing.input_dir = str(source_path)
                logger.info(f"--source points to directory; batch processing {settings.processing.input_dir}")
            else:
                logger.error(f"--source path not found: {args.source}")
                sys.exit(1)

        if args.super_res:
            sr_input = args.super_res
            sr_output = args.super_res_output
            if sr_output is None:
                sr_path = Path(sr_input)
                sr_output = str(
                    sr_path.with_name(f"{sr_path.stem}_superres{sr_path.suffix or '.png'}")
                )
            try:
                run_super_resolution_test(
                    settings,
                    sr_input,
                    sr_output,
                    scale_override=args.super_res_scale,
                    logger=logger,
                )
                logger.info("Super-resolution only run finished.")
                sys.exit(0)
            except Exception as exc:
                logger.error(f"Super-resolution run failed: {exc}", exc_info=True)
                sys.exit(1)

        # Log GPU information
        gpu_info = MemoryManager.get_gpu_info()
        if gpu_info["cuda_available"]:
            logger.info(f"CUDA available with {gpu_info['device_count']} GPUs:")
            for device in gpu_info["devices"]:
                logger.info(f"  GPU {device['id']}: {device['name']} ({device['total_memory_gb']:.1f}GB)")
        else:
            logger.warning("CUDA not available - using CPU only")
        
        preview_only = settings.processing.preview_preprocessed_only
        
        pipeline = None
        if preview_only:
            logger.info("Preprocess-only mode selected; skipping diffusion model loading.")
        else:
            original_meitu_file = settings.model.meitu_file
            # Force model selection if specified
            if args.model == "base":
                logger.info("Forced to use base model")
                # Temporarily hide MeiTu file to force base model
                settings.model.meitu_file = "nonexistent.safetensors"
            elif args.model == "meitu":
                if not settings.meitu_file_exists():
                    logger.error(f"MeiTu model file not found: {settings.model.meitu_file}")
                    sys.exit(1)
            
            # Load model
            logger.info("Loading model...")
            model_loader = ModelLoader(settings)
            pipeline = model_loader.load_model()
            
            if pipeline is None:
                logger.error("Failed to load model")
                sys.exit(1)
            
            # Restore original file path if it was modified
            if args.model == "base":
                settings.model.meitu_file = original_meitu_file
        
        # Initialize image processor
        image_processor = ImageProcessor(pipeline, settings)
        
        # Process images
        if single_target:
            # Process single image
            logger.info(f"Processing single image: {single_target}")
            success = image_processor.process_single_file(single_target)
            
            if success:
                logger.info("Single image processing completed successfully")
            else:
                logger.error("Single image processing failed")
                sys.exit(1)
        else:
            # Process directory
            logger.info(f"Processing images from directory: {settings.processing.input_dir}")
            results = image_processor.process_images()
            
            # Summary
            total = len(results)
            successful = sum(1 for _, success, _ in results if success)
            failed = total - successful
            
            logger.info(f"Processing complete: {successful}/{total} images processed successfully")
            
            if failed > 0:
                logger.warning(f"{failed} images failed to process")
                for filename, success, error in results:
                    if not success:
                        logger.error(f"  {filename}: {error}")
        
        logger.info("🎉 Beauty portrait retouching complete!")
        logger.info(f"Check the '{settings.processing.output_dir}' folder for results.")
        
    except KeyboardInterrupt:
        logger.info("Processing interrupted by user")
        sys.exit(130)
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

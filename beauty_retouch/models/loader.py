"""
Model loading and management for beauty portrait retouching.
"""

import os
import torch
from typing import Optional, Dict, Any
import logging
from safetensors import safe_open
from diffusers import QwenImageEditPipeline, QwenImageTransformer2DModel
from accelerate import init_empty_weights, load_checkpoint_and_dispatch, dispatch_model, infer_auto_device_map

from ..config.settings import Settings
from ..utils.memory import MemoryManager
from ..utils.file_utils import FileUtils

logger = logging.getLogger(__name__)


class ModelLoader:
    """Handles loading and setup of Qwen Image Edit models."""
    
    def __init__(self, settings: Settings):
        """
        Initialize ModelLoader with settings.
        
        Args:
            settings: Configuration settings
        """
        self.settings = settings
        self.pipeline: Optional[QwenImageEditPipeline] = None
        self.gpu_info = MemoryManager.get_gpu_info()
        
        # Setup memory optimization
        MemoryManager.setup_memory_optimization()
        
        logger.info(f"Initialized ModelLoader with {self.gpu_info['device_count']} GPUs")
    
    def load_model(self) -> QwenImageEditPipeline:
        """
        Load the appropriate model (base or MeiTu).
        
        Returns:
            Configured QwenImageEditPipeline
        """
        if self.settings.meitu_file_exists():
            logger.info("MeiTu model file found, loading MeiTu model...")
            self.pipeline = self._load_meitu_model()
        else:
            logger.info("MeiTu model not found, loading base model...")
            self.pipeline = self._load_base_model()
        
        # Setup pipeline optimizations
        self._setup_pipeline_optimizations()
        
        return self.pipeline
    
    def _load_base_model(self) -> QwenImageEditPipeline:
        """Load the base Qwen Image Edit model with memory optimization."""
        logger.info("Loading base Qwen-Image-Edit pipeline...")
        
        # Load pipeline on CPU first
        dtype = torch.bfloat16 if self.gpu_info["cuda_available"] else torch.float32
        pipeline = QwenImageEditPipeline.from_pretrained(
            self.settings.model.base_model,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            device_map=None  # Keep on CPU initially
        )
        
        # Distribute across GPUs
        self._distribute_pipeline_components(pipeline)
        
        return pipeline
    
    def _load_meitu_model(self) -> QwenImageEditPipeline:
        """Load the MeiTu fine-tuned model with memory optimization."""
        logger.info("Loading MeiTu model with aggressive memory optimization...")
        
        # Step 1: Load base pipeline
        pipeline = self._load_base_pipeline_cpu()
        
        # Step 2: Load and convert MeiTu weights
        transformer = self._load_meitu_transformer()
        
        # Step 3: Replace transformer in pipeline
        pipeline.transformer = transformer
        
        # Step 4: Distribute other components
        self._distribute_other_components(pipeline)
        
        return pipeline
    
    def _load_base_pipeline_cpu(self) -> QwenImageEditPipeline:
        """Load base pipeline on CPU."""
        logger.info("Loading base pipeline on CPU...")
        
        dtype = torch.bfloat16 if self.gpu_info["cuda_available"] else torch.float32
        return QwenImageEditPipeline.from_pretrained(
            self.settings.model.base_model,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            device_map=None
        )
    
    def _load_meitu_transformer(self) -> QwenImageTransformer2DModel:
        """Load MeiTu transformer with intelligent caching."""
        logger.info("Loading MeiTu transformer...")
        
        # Check if we already have a cached converted model
        cached_model_path = self.settings.model.local_tmp_dir
        cache_valid = self._is_cache_valid(cached_model_path)
        
        if cache_valid:
            logger.info("Found valid cached MeiTu model, loading from cache...")
            return self._load_cached_transformer()
        else:
            logger.info("No valid cache found, converting MeiTu model...")
            return self._convert_and_cache_meitu_model()
    
    def _is_cache_valid(self, cache_path: str) -> bool:
        """Check if the cached model is valid and up-to-date."""
        # Check if cache directory exists and has model files
        if not os.path.exists(cache_path):
            return False
        
        # Check if essential files exist
        config_file = os.path.join(cache_path, "config.json")
        model_files = [f for f in os.listdir(cache_path) if f.endswith(".safetensors")]
        
        if not os.path.exists(config_file) or not model_files:
            logger.info("Cache incomplete: missing config or model files")
            return False
        
        # Check if cache is newer than source file
        try:
            cache_time = os.path.getmtime(config_file)
            source_time = os.path.getmtime(self.settings.model.meitu_file)
            
            if source_time > cache_time:
                logger.info("Cache is older than source file")
                return False
                
        except OSError:
            return False
        
        logger.info("Cache is valid and up-to-date")
        return True
    
    def _load_cached_transformer(self) -> QwenImageTransformer2DModel:
        """Load transformer from cached converted model."""
        logger.info("Loading transformer from cache...")
        
        if not self.gpu_info["cuda_available"] or self.gpu_info["device_count"] == 0:
            logger.info("CUDA unavailable - loading cached transformer fully on CPU.")
            return QwenImageTransformer2DModel.from_pretrained(
                self.settings.model.local_tmp_dir,
                torch_dtype=torch.float32,
                device_map=None
            )
        
        with init_empty_weights():
            empty_transformer = QwenImageTransformer2DModel.from_pretrained(
                self.settings.model.local_tmp_dir,
                torch_dtype=torch.bfloat16
            )
        
        # Get memory config for available GPUs
        max_memory = {i: "13.5GiB" for i in range(self.gpu_info["device_count"])}
        
        return load_checkpoint_and_dispatch(
            empty_transformer,
            self.settings.model.local_tmp_dir,
            device_map="auto",
            dtype=torch.bfloat16,
            max_memory=max_memory,
            offload_folder=self.settings.model.offload_cache_dir,
            offload_state_dict=True,
            no_split_module_classes=["QwenImageTransformerBlock"]
        )
    
    def _convert_and_cache_meitu_model(self) -> QwenImageTransformer2DModel:
        """Convert MeiTu model and cache it for future use."""
        logger.info("Converting MeiTu model (this will take a while but only needs to be done once)...")
        
        # Create temporary directory for chunks
        FileUtils.safe_create_directory(self.settings.model.temp_chunks_dir)
        
        try:
            # Process FP8 weights in chunks
            chunk_files = self._process_fp8_weights_to_disk()
            
            # Load base transformer
            transformer = self._load_base_transformer()
            
            # Apply chunks to transformer
            self._apply_chunks_to_transformer(transformer, chunk_files)
            
            # Save converted model to cache
            logger.info("Saving converted model to cache for future use...")
            transformer.save_pretrained(self.settings.model.local_tmp_dir)
            
            # Clear the CPU transformer
            del transformer
            MemoryManager.clear_all_memory()
            
            # Load the cached version with sharding
            return self._load_cached_transformer()
            
        finally:
            # Cleanup temporary files
            FileUtils.cleanup_temp_directory(self.settings.model.temp_chunks_dir)
    
    def _process_fp8_weights_to_disk(self) -> list:
        """Process FP8 weights in chunks and save to disk."""
        chunk_files = []
        
        with safe_open(self.settings.model.meitu_file, framework="pt", device="cpu") as f:
            keys = list(f.keys())
            logger.info(f"Found {len(keys)} tensors in MeiTu model")
            
            chunk_size = self.settings.model.chunk_size
            num_chunks = (len(keys) + chunk_size - 1) // chunk_size
            
            for i in range(0, len(keys), chunk_size):
                chunk_keys = keys[i:i + chunk_size]
                chunk_idx = i // chunk_size
                
                logger.info(f"Processing chunk {chunk_idx + 1}/{num_chunks}")
                
                chunk_data = {}
                for key in chunk_keys:
                    tensor = f.get_tensor(key)
                    # Fix key if needed
                    fixed_key = key
                    if fixed_key.startswith("module."):
                        fixed_key = fixed_key[len("module."):]
                    chunk_data[fixed_key] = tensor.to(torch.bfloat16)
                
                # Save chunk to disk
                chunk_file = os.path.join(
                    self.settings.model.temp_chunks_dir, 
                    f"chunk_{chunk_idx}.pt"
                )
                torch.save(chunk_data, chunk_file)
                chunk_files.append(chunk_file)
                
                # Clean up
                del chunk_data
                MemoryManager.clear_all_memory()
        
        return chunk_files
    
    def _load_base_transformer(self) -> QwenImageTransformer2DModel:
        """Load base transformer model."""
        logger.info("Loading base transformer...")
        
        dtype = torch.bfloat16 if self.gpu_info["cuda_available"] else torch.float32
        with init_empty_weights():
            return QwenImageTransformer2DModel.from_pretrained(
                self.settings.model.base_model,
                subfolder="transformer",
                torch_dtype=dtype,
                low_cpu_mem_usage=True
            )
    
    def _apply_chunks_to_transformer(self, transformer: QwenImageTransformer2DModel, chunk_files: list):
        """Apply weight chunks to transformer."""
        logger.info("Applying state dict from chunks...")
        
        for i, chunk_file in enumerate(chunk_files):
            logger.info(f"Loading chunk {i+1}/{len(chunk_files)}")
            
            chunk_data = torch.load(chunk_file, map_location='cpu')
            transformer.load_state_dict(chunk_data, strict=False)
            
            # Clean up
            del chunk_data
            MemoryManager.clear_all_memory()
    
    def _load_sharded_transformer(self) -> QwenImageTransformer2DModel:
        """Load transformer with sharding across GPUs."""
        logger.info("Loading sharded transformer with disk offload...")
        
        if not self.gpu_info["cuda_available"] or self.gpu_info["device_count"] == 0:
            logger.info("CUDA unavailable - returning cached transformer on CPU instead of sharding.")
            return QwenImageTransformer2DModel.from_pretrained(
                self.settings.model.local_tmp_dir,
                torch_dtype=torch.float32,
                device_map=None
            )
        
        with init_empty_weights():
            empty_transformer = QwenImageTransformer2DModel.from_pretrained(
                self.settings.model.local_tmp_dir,
                torch_dtype=torch.bfloat16
            )
        
        # Get memory config for available GPUs
        max_memory = self.settings.get_device_memory_config(self.gpu_info["device_count"])
        
        return load_checkpoint_and_dispatch(
            empty_transformer,
            self.settings.model.local_tmp_dir,
            device_map="auto",
            dtype=torch.bfloat16,
            max_memory=max_memory,
            offload_folder=self.settings.model.offload_cache_dir,
            offload_state_dict=True,
            no_split_module_classes=["QwenImageTransformerBlock"]
        )
    
    def _distribute_pipeline_components(self, pipeline: QwenImageEditPipeline):
        """Use a simpler, more reliable distribution strategy."""
        if not self.gpu_info["cuda_available"]:
            logger.warning("CUDA not available, keeping pipeline on CPU")
            return
        
        logger.info("Using simple GPU distribution strategy...")
        
        # Simple approach: Use only GPU 0 for the transformer to avoid device mismatch issues
        # Keep text encoder and VAE on CPU to save memory
        try:
            pipeline.transformer.to("cuda:0")
            logger.info("Transformer moved to GPU 0")
        except Exception as e:
            logger.warning(f"Could not move transformer to GPU: {e}")
            logger.info("Keeping transformer on CPU")
        
        # Keep text encoder and VAE on CPU
        logger.info("Text encoder and VAE kept on CPU for maximum memory efficiency")
        logger.info("This avoids device mismatch issues and saves GPU memory for inference")
    
    def _distribute_other_components(self, pipeline: QwenImageEditPipeline):
        """Keep other components on CPU to save GPU memory for inference."""
        logger.info("Keeping text encoder and VAE on CPU for maximum GPU memory availability...")
        
        # Don't move anything to GPU - keep text encoder and VAE on CPU
        # This leaves maximum GPU memory available for inference operations
        logger.info("Text encoder and VAE will remain on CPU")
        logger.info("GPU memory reserved for inference operations")
    
    def _setup_pipeline_optimizations(self):
        """Setup pipeline optimizations."""
        if self.pipeline is None:
            return
        
        # Set attention processor
        try:
            self.pipeline.transformer.set_default_attn_processor("sdpa")
            logger.info("SDPA attention processor enabled")
        except AttributeError:
            logger.info("SDPA attention processor not available, using default")
        
        # Disable progress bar for cleaner output
        self.pipeline.set_progress_bar_config(disable=True)
        
        logger.info("Pipeline optimizations applied")
    
    def get_pipeline(self) -> Optional[QwenImageEditPipeline]:
        """Get the loaded pipeline."""
        return self.pipeline

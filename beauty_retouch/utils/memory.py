"""
Memory management utilities for efficient GPU/CPU memory usage.
"""

import gc
import torch
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class MemoryManager:
    """Utility class for managing GPU and CPU memory efficiently."""
    
    @staticmethod
    def clear_gpu_cache():
        """Clear GPU cache for all available devices."""
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                with torch.cuda.device(i):
                    torch.cuda.empty_cache()
    
    @staticmethod
    def force_garbage_collection():
        """Force Python garbage collection."""
        gc.collect()
    
    @staticmethod
    def clear_all_memory():
        """Clear both GPU cache and force garbage collection."""
        MemoryManager.clear_gpu_cache()
        MemoryManager.force_garbage_collection()
    
    @staticmethod
    def setup_memory_optimization():
        """Setup PyTorch memory optimization settings."""
        # Set TF32 for faster computation on newer GPUs
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        
        # Initial cache clear
        MemoryManager.clear_gpu_cache()
    
    @staticmethod
    def get_gpu_info() -> dict:
        """Get information about available GPUs."""
        if not torch.cuda.is_available():
            return {"cuda_available": False, "device_count": 0, "devices": []}
        
        device_count = torch.cuda.device_count()
        devices = []
        
        for i in range(device_count):
            props = torch.cuda.get_device_properties(i)
            devices.append({
                "id": i,
                "name": torch.cuda.get_device_name(i),
                "total_memory_gb": props.total_memory / 1024**3,
                "memory_allocated_gb": torch.cuda.memory_allocated(i) / 1024**3,
                "memory_reserved_gb": torch.cuda.memory_reserved(i) / 1024**3
            })
        
        return {
            "cuda_available": True,
            "device_count": device_count,
            "devices": devices
        }
    
    @staticmethod
    def log_memory_usage():
        """Log current memory usage for debugging."""
        gpu_info = MemoryManager.get_gpu_info()
        
        if gpu_info["cuda_available"]:
            logger.info(f"GPU Memory Usage:")
            for device in gpu_info["devices"]:
                logger.info(
                    f"  GPU {device['id']} ({device['name']}): "
                    f"{device['memory_allocated_gb']:.2f}GB allocated, "
                    f"{device['memory_reserved_gb']:.2f}GB reserved, "
                    f"{device['total_memory_gb']:.2f}GB total"
                )
        else:
            logger.info("CUDA not available")
    
    @classmethod
    def context_manager(cls):
        """Context manager for automatic memory cleanup."""
        return MemoryCleanupContext()


class MemoryCleanupContext:
    """Context manager for automatic memory cleanup."""
    
    def __enter__(self):
        MemoryManager.clear_all_memory()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        MemoryManager.clear_all_memory()
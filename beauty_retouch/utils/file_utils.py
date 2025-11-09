"""
File handling utilities for image processing and model management.
"""

import os
import glob
import re
from pathlib import Path
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)


class FileUtils:
    """Utility class for file operations."""
    
    _NATURAL_SORT_PATTERN = re.compile(r"(\d+)")
    
    @staticmethod
    def find_images(directory: str, extensions: List[str]) -> List[str]:
        """
        Find all image files in a directory with given extensions.
        
        Args:
            directory: Directory to search in
            extensions: List of file extensions (e.g., ['*.jpg', '*.png'])
            
        Returns:
            List of image file paths
        """
        image_files = []
        
        for ext in extensions:
            # Search for lowercase extensions
            image_files.extend(glob.glob(os.path.join(directory, ext)))
            # Search for uppercase extensions
            image_files.extend(glob.glob(os.path.join(directory, ext.upper())))
        
        # Sort for consistent ordering
        image_files = sorted(image_files, key=FileUtils._natural_key)
        
        logger.info(f"Found {len(image_files)} images in {directory}")
        return image_files
    
    @staticmethod
    def generate_output_filename(
        input_path: str, 
        output_dir: str, 
        suffix: str = "_beauty_retouched",
        extension: str = "png"
    ) -> Tuple[str, str]:
        """
        Generate output filename and full path.
        
        Args:
            input_path: Input image file path
            output_dir: Output directory
            suffix: Suffix to add to filename
            extension: Output file extension
            
        Returns:
            Tuple of (output_filename, output_full_path)
        """
        input_name = Path(input_path).stem
        output_filename = f"{input_name}{suffix}.{extension}"
        output_path = os.path.join(output_dir, output_filename)
        
        return output_filename, output_path
    
    @staticmethod
    def cleanup_temp_directory(directory: str):
        """
        Safely remove a temporary directory and its contents.
        
        Args:
            directory: Directory to remove
        """
        if os.path.exists(directory):
            try:
                # Remove all files in directory
                for file_path in glob.glob(os.path.join(directory, "*")):
                    os.remove(file_path)
                
                # Remove directory
                os.rmdir(directory)
                logger.info(f"Cleaned up temporary directory: {directory}")
                
            except OSError as e:
                logger.warning(f"Could not fully clean up {directory}: {e}")
    
    @staticmethod
    def safe_create_directory(directory: str):
        """
        Safely create a directory, handling existing directories.
        
        Args:
            directory: Directory path to create
        """
        try:
            os.makedirs(directory, exist_ok=True)
            logger.debug(f"Ensured directory exists: {directory}")
        except OSError as e:
            logger.error(f"Could not create directory {directory}: {e}")
            raise
    
    @staticmethod
    def get_file_size_mb(file_path: str) -> float:
        """
        Get file size in MB.
        
        Args:
            file_path: Path to file
            
        Returns:
            File size in MB
        """
        if os.path.exists(file_path):
            size_bytes = os.path.getsize(file_path)
            return size_bytes / (1024 * 1024)
        return 0.0
    
    @staticmethod
    def ensure_directory_writable(directory: str) -> bool:
        """
        Check if directory exists and is writable.
        
        Args:
            directory: Directory to check
            
        Returns:
            True if directory is writable, False otherwise
        """
        if not os.path.exists(directory):
            try:
                FileUtils.safe_create_directory(directory)
            except OSError:
                return False
        
        return os.access(directory, os.W_OK)

    @staticmethod
    def _natural_key(path: str):
        """
        Produce a key that keeps parent directories grouped while
        sorting numeric chunks in filenames in ascending order.
        """
        parent = str(Path(path).parent).lower()
        name = os.path.basename(path)
        parts = FileUtils._NATURAL_SORT_PATTERN.split(name)
        processed = tuple(
            int(part) if part.isdigit() else part.lower()
            for part in parts
            if part
        )
        return (parent, processed, name.lower())

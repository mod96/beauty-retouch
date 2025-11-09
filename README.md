# Beauty Portrait Retouch

A modular, professional-grade AI-powered beauty portrait retouching application using Qwen Image Edit models.

## Features

- **Multiple Model Support**: Supports both base Qwen Image Edit model and fine-tuned MeiTu model
- **Memory Efficient**: Advanced memory management for handling large models on consumer GPUs
- **Multi-GPU Support**: Automatic distribution across multiple GPUs with disk offloading
- **Batch Processing**: Process entire directories of images automatically
- **Configurable**: Extensive configuration options for different use cases
- **Professional Output**: High-quality beauty enhancement with natural results
- **Deterministic Refinements**: Optional head slimming, leg elongation, and tone balancing tuned for Korean wedding aesthetics

## Installation

1. Clone or download this repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. (Optional) Install as a package:
   ```bash
   pip install -e .
   ```

## Quick Start

### Process all images in a directory:
```bash
python main_new.py
```

### Process a single image:
```bash
python main_new.py --single path/to/image.jpg
```

### Custom input/output directories:
```bash
python main_new.py --input /path/to/images --output /path/to/results
```

## Advanced Usage

### Force model selection:
```bash
# Use base model
python main_new.py --model base

# Use MeiTu model (if available)
python main_new.py --model meitu
```

### Adjust quality settings:
```bash
# Higher quality (slower)
python main_new.py --steps 60 --guidance 8.0

# Faster processing (lower quality)
python main_new.py --steps 20 --guidance 4.0
```

### Enable geometric refinements (optional dependencies)
Install OpenCV and MediaPipe to activate pre/post-processing that subtly shrinks faces before diffusion and smooths clothing afterwards:
```bash
pip install opencv-python mediapipe
```

### Enable debug logging:
```bash
python main_new.py --log-level DEBUG --log-file debug.log
```

## Model Setup

### Base Model
The base Qwen Image Edit model will be downloaded automatically from Hugging Face.

### MeiTu Model (Optional)
For enhanced results, download the MeiTu fine-tuned model:
```bash
wget https://huggingface.co/valiantcat/Qwen-Image-Edit-MeiTu/resolve/main/qwen_image_edit_meitu_fp8_e4m3fn.safetensors
```

## Directory Structure

```
beauty_retouch/
├── __init__.py
├── config/
│   ├── __init__.py
│   └── settings.py          # Configuration management
├── models/
│   ├── __init__.py
│   └── loader.py            # Model loading and setup
├── processing/
│   ├── __init__.py
│   └── image_processor.py   # Image processing and inference
└── utils/
    ├── __init__.py
    ├── memory.py            # Memory management
    ├── file_utils.py        # File handling utilities
    └── logging_config.py    # Logging configuration
```

## Configuration

The application uses a hierarchical configuration system:

- **ModelConfig**: Model loading, memory settings, inference parameters
- **PreProcessingConfig**: Controls face shrinking before diffusion to keep shrink artifacts minimal
- **PromptsConfig**: Beauty enhancement prompts and negative prompts
- **ProcessingConfig**: Input/output directories, file formats
- **PostProcessingConfig**: Controls face smoothing, leg lengthening, skin tone, and smoothing strength

All settings can be customized by modifying `beauty_retouch/config/settings.py`.

## Memory Requirements

- **Minimum**: 16GB GPU memory (base model, single GPU)
- **Recommended**: 32GB+ GPU memory (MeiTu model, multi-GPU)
- **CPU Memory**: 32GB+ for large model loading

The application automatically optimizes memory usage and provides fallback options for limited memory systems.

## Beauty Enhancement Features

- Soft cinematic lighting with balanced natural colors
- Luminous and smooth skin refinement
- Feminine elegance enhancement for women (smaller face, refined jawline)
- Masculine charm enhancement for men (broader shoulders, defined jawline)
- Preservation of natural identities and expressions
- Professional color tone and aesthetic harmony
- Optional pose-aware leg lengthening and face slimming for classic Korean wedding proportions

## Troubleshooting

### Out of Memory Errors
- Reduce `--steps` parameter (e.g., `--steps 20`)
- Lower `--guidance` parameter (e.g., `--guidance 3.0`)
- Use base model instead of MeiTu model (`--model base`)

### Slow Processing
- Ensure CUDA is properly installed
- Use fewer inference steps for faster processing
- Check GPU memory usage with `nvidia-smi`

### Model Loading Issues
- Ensure stable internet connection for model downloads
- Check available disk space (models require several GB)
- Verify Hugging Face access tokens if needed

## Acknowledgments

- Qwen Image Edit model by Alibaba DAMO Academy
- MeiTu fine-tuned model by valiantcat
- Built with 🤗 Transformers and 🤗 Diffusers

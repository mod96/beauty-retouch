# pip install --upgrade diffusers>=0.36.0 transformers accelerate torch torchvision torchaudio safetensors
import os, torch, glob, gc, json
from pathlib import Path
from safetensors.torch import load_file
from safetensors import safe_open
from diffusers import QwenImageEditPipeline, QwenImageTransformer2DModel
from accelerate import init_empty_weights, load_checkpoint_and_dispatch, dispatch_model, infer_auto_device_map

# Memory optimization settings
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.cuda.empty_cache()

print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)} - {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f}GB")

HF_MEITU_REPO = "valiantcat/Qwen-Image-Edit-MeiTu"
FP8_FILE = "qwen_image_edit_meitu_fp8_e4m3fn.safetensors"  # from the MeiTu repo
LOCAL_TMP_DIR = "./meitu_transformer_bf16"

os.makedirs(LOCAL_TMP_DIR, exist_ok=True)

# Check if FP8 file exists
if not os.path.exists(FP8_FILE):
    print(f"Warning: {FP8_FILE} not found. Using base Qwen model instead.")
    print("If you want to use the MeiTu model, download it first:")
    print(f"wget https://huggingface.co/{HF_MEITU_REPO}/resolve/main/{FP8_FILE}")
    
    # Use base model with memory optimization
    print("Loading base Qwen-Image-Edit pipeline with memory optimization...")
    
    # First load on CPU
    pipe = QwenImageEditPipeline.from_pretrained(
        "Qwen/Qwen-Image-Edit", 
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map=None  # Keep on CPU initially
    )
    
    # Now use accelerate to distribute across GPUs
    print("Distributing pipeline across GPUs...")
    
    # Create offload directory
    os.makedirs("./offload_cache", exist_ok=True)
    
    # Create device map for the transformer with more aggressive disk offloading
    transformer_device_map = infer_auto_device_map(
        pipe.transformer, 
        max_memory={0: "13.5GiB", 1: "13.5GiB", 2: "13.5GiB"},
        no_split_module_classes=["QwenImageTransformerBlock"]
    )
    
    print(f"Transformer device map: {transformer_device_map}")
    
    # Create offload directory with proper permissions
    offload_dir = "./offload_cache"
    os.makedirs(offload_dir, exist_ok=True)
    
    # Dispatch transformer across GPUs
    pipe.transformer = dispatch_model(
        pipe.transformer, 
        device_map=transformer_device_map,
        offload_dir=offload_dir
    )
    
    # Keep other components on CPU initially and only move VAE to GPU for inference
    print("Keeping text encoder and VAE on CPU for memory efficiency...")
    print("Base model loaded and distributed successfully!")
    
else:
    # MeiTu loading code with extreme memory optimization
    print("Loading MeiTu model with memory optimization...")
    
    # Use much more conservative memory approach
    print("Step 1: Loading base pipeline on CPU...")
    pipe = QwenImageEditPipeline.from_pretrained(
        "Qwen/Qwen-Image-Edit", 
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map=None  # Keep everything on CPU initially
    )
    
    # Create offload directories
    os.makedirs("./offload_cache", exist_ok=True)
    os.makedirs(LOCAL_TMP_DIR, exist_ok=True)
    
    # Step 2: Load FP8 weights with disk-based chunking to avoid OOM
    print("Step 2: Loading FP8 weights with disk caching...")
    
    # Create temporary directory for chunk storage
    chunk_dir = "./temp_chunks"
    os.makedirs(chunk_dir, exist_ok=True)
    
    # Load weights incrementally using memory mapping and save chunks to disk
    chunk_size = 25  # Even smaller chunks
    chunk_files = []
    
    with safe_open(FP8_FILE, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        print(f"Found {len(keys)} tensors in MeiTu model")
        
        # Process in small chunks and save to disk
        for i in range(0, len(keys), chunk_size):
            chunk_keys = keys[i:i + chunk_size]
            chunk_idx = i // chunk_size
            print(f"Processing chunk {chunk_idx + 1}/{(len(keys) + chunk_size - 1)//chunk_size}")
            
            chunk_data = {}
            for key in chunk_keys:
                tensor = f.get_tensor(key)
                # Fix key if needed
                fixed_key = key
                if fixed_key.startswith("module."):
                    fixed_key = fixed_key[len("module."):]
                chunk_data[fixed_key] = tensor.to(torch.bfloat16)
                
            # Save chunk to disk
            chunk_file = os.path.join(chunk_dir, f"chunk_{chunk_idx}.pt")
            torch.save(chunk_data, chunk_file)
            chunk_files.append(chunk_file)
            
            # Clear chunk from memory immediately
            del chunk_data
            torch.cuda.empty_cache()
            gc.collect()

    print("Step 3: Loading transformer and applying weights from disk chunks...")
    
    # Load empty transformer
    with init_empty_weights():
        base_tr = QwenImageTransformer2DModel.from_pretrained(
            "Qwen/Qwen-Image-Edit", 
            subfolder="transformer",
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True
        )

    # Load and apply chunks one by one
    print("Step 4: Applying state dict from chunks...")
    for i, chunk_file in enumerate(chunk_files):
        print(f"Loading chunk {i+1}/{len(chunk_files)}")
        chunk_data = torch.load(chunk_file, map_location='cpu')
        
        # Apply this chunk's weights
        missing, unexpected = base_tr.load_state_dict(chunk_data, strict=False)
        
        # Clean up
        del chunk_data
        torch.cuda.empty_cache()
        gc.collect()
    
    # Clean up chunk files
    print("Cleaning up temporary chunks...")
    for chunk_file in chunk_files:
        os.remove(chunk_file)
    os.rmdir(chunk_dir)

    # Step 5: Save transformer for sharding
    print("Step 5: Saving transformer for sharding...")
    base_tr.save_pretrained(LOCAL_TMP_DIR)
    
    # Clear the CPU transformer
    del base_tr
    torch.cuda.empty_cache()
    gc.collect()

    # Step 6: Load with extreme memory conservation
    print("Step 6: Loading sharded transformer with disk offload...")
    
    with init_empty_weights():
        empty_tr = QwenImageTransformer2DModel.from_pretrained(
            LOCAL_TMP_DIR,
            torch_dtype=torch.bfloat16
        )

    # Very conservative memory allocation with heavy disk offload
    max_mem = {0: "13.5GiB", 1: "13.5GiB", 2: "13.5GiB"}
    
    sharded_tr = load_checkpoint_and_dispatch(
        empty_tr,
        LOCAL_TMP_DIR,
        device_map="auto",
        dtype=torch.bfloat16,
        max_memory=max_mem,
        offload_folder="./offload_cache",
        offload_state_dict=True,
        no_split_module_classes=["QwenImageTransformerBlock"]
    )

    # Replace the transformer in the pipeline
    pipe.transformer = sharded_tr
    print("MeiTu model loaded successfully with disk offload!")

    # Now distribute other pipeline components across remaining GPU memory
    print("Distributing text encoder and VAE...")
    
    # Move text encoder to GPU 0 (it should have some free memory)
    try:
        text_encoder_device_map = infer_auto_device_map(
            pipe.text_encoder,
            max_memory={0: "3GiB", 1: "3GiB", 2: "3GiB"},  # Use remaining memory
            no_split_module_classes=["Qwen2VLDecoderLayer"]
        )
        print(f"Text encoder device map: {text_encoder_device_map}")
        
        pipe.text_encoder = dispatch_model(
            pipe.text_encoder,
            device_map=text_encoder_device_map,
            offload_dir="./offload_cache"
        )
        print("Text encoder distributed successfully!")
    except Exception as e:
        print(f"Could not distribute text encoder: {e}")
        print("Keeping text encoder on CPU")
    
    # Move VAE to GPU (smaller, should fit)
    try:
        pipe.vae.to("cuda:0")
        print("VAE moved to GPU 0")
    except Exception as e:
        print(f"Could not move VAE to GPU: {e}")
        print("Keeping VAE on CPU")

# Usual speedups / safety margins
try:
    pipe.transformer.set_default_attn_processor("sdpa")
except AttributeError:
    print("SDPA attention processor not available, using default")
    
pipe.set_progress_bar_config(disable=True)

# Process all images in input folder for beauty portrait retouching
from diffusers.utils import load_image
import glob
from pathlib import Path

# Define input and output directories
input_dir = "./input"
output_dir = "./outputs"

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# Single optimized beauty portrait retouch prompt combining all enhancement suggestions
beauty_prompt = (
    "Enhance the photo with bright soft cinematic lighting and balanced natural colors; "
    "refine skin to be luminous and smooth; "
    "for women, delicately emphasize feminine elegance with slightly smaller face, refined jawline, and graceful proportions; "
    "for men, enhance masculine charm with confident posture, broader shoulders, defined jawline, and slightly longer legs; "
    "preserve both individuals’ real identities, natural expressions, and authentic happiness."
)
negative_prompt = (
    "overedited, plastic skin, identity change, distorted body, doll-like, artificial smile, uncanny face, deformed limbs, low brightness"
)

# Get all image files from input directory
image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
image_files = []
for ext in image_extensions:
    image_files.extend(glob.glob(os.path.join(input_dir, ext)))
    image_files.extend(glob.glob(os.path.join(input_dir, ext.upper())))

print(f"Found {len(image_files)} images to process...")
print(f"Using prompt: {beauty_prompt}")

# Process each image
for i, image_path in enumerate(image_files):
    try:
        print(f"\nProcessing image {i+1}/{len(image_files)}: {os.path.basename(image_path)}")
        
        # Load the image
        img = load_image(image_path)
        
        # Generate the retouched image
        print("Applying beauty enhancement...")
        
        try:
            # Clear all GPU caches before inference
            for j in range(torch.cuda.device_count()):
                torch.cuda.empty_cache()
            
            # Force garbage collection
            gc.collect()
            
            # Use device context for better memory management
            with torch.cuda.device("cuda:0"):
                out = pipe(
                    image=img, 
                    prompt=beauty_prompt, 
                    negative_prompt=negative_prompt,
                    num_inference_steps=40, 
                    guidance_scale=6
                ).images[0]
            
        except torch.OutOfMemoryError as e:
            print(f"OOM during inference: {e}")
            print("Trying with reduced parameters...")
            
            # Try with fewer inference steps and lower guidance
            torch.cuda.empty_cache()
            gc.collect()
            
            with torch.cuda.device("cuda:0"):
                out = pipe(
                    image=img, 
                    prompt=beauty_prompt, 
                    negative_prompt=negative_prompt,
                    num_inference_steps=20,  # Reduced steps
                    guidance_scale=3.0       # Reduced guidance
                ).images[0]
        
        # Save with descriptive filename
        input_name = Path(image_path).stem
        output_filename = f"{input_name}_beauty_retouched.png"
        output_path = os.path.join(output_dir, output_filename)
        out.save(output_path)
        
        print(f"✓ Saved retouched image: {output_filename}")
        
    except Exception as e:
        print(f"✗ Error processing {os.path.basename(image_path)}: {str(e)}")
        continue

print(f"\n🎉 Beauty portrait retouching complete! Check the '{output_dir}' folder for results.")

"""
Configuration settings for beauty portrait retouching.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
import os


@dataclass
class ModelConfig:
    """Configuration for model loading and inference."""
    
    # Model repositories and files
    base_model: str = "Qwen/Qwen-Image-Edit"
    meitu_repo: str = "valiantcat/Qwen-Image-Edit-MeiTu"
    meitu_file: str = "qwen_image_edit_meitu_fp8_e4m3fn.safetensors"
    
    # Memory settings
    max_memory_per_gpu: str = "14GiB"
    chunk_size: int = 25
    
    # Directories
    local_tmp_dir: str = "./meitu_transformer_bf16"
    offload_cache_dir: str = "./offload_cache"
    temp_chunks_dir: str = "./temp_chunks"
    
    # Inference settings
    num_inference_steps: int = 30
    guidance_scale: float = 2.35
    edit_strength: float = 0.003
    image_guidance_scale: float = 2.65
    deterministic_per_image: bool = True
    generator_seed: Optional[int] = None
    fallback_steps: int = 24
    fallback_guidance: float = 2.2


@dataclass
class PreProcessingConfig:
    """Configuration for input preprocessing adjustments before diffusion."""
    
    enable_face_shrink: bool = True
    face_shrink_ratio: float = 0.985
    min_face_fraction: float = 0.15  # below this fraction of frame width/height skip
    max_face_fraction: float = 0.38  # above this fully apply shrinking ratio
    face_detection_confidence: float = 0.45
    face_frontality_threshold: float = 0.18
    max_rotation_degrees: float = 12.0
    head_focus_intensity: float = 0.82  # scales chin/hair refinement without inflating cheeks
    head_focus_bias: float = 0.85  # 0..1 keeps core facial volume intact
    chin_focus_ratio: float = 0.34  # 0..1 relative portion emphasized near chin
    hair_focus_ratio: float = 0.28  # 0..1 relative portion emphasized near hairline
    head_focus_softness: float = 1.1  # >1 softens transition between focus zones
    head_global_floor: float = 0.8  # ensures whole head mask gets scaled, avoiding face-only shrink
    head_mask_expand: float = 0.12  # expands ellipse coverage to include full hair volume
    perspective_anchor: float = 0.52  # relative vertical position where subject is neutral
    perspective_strength: float = 0.25  # how much closer subjects (lower in frame) get extra shrink
    head_size_balance_strength: float = 0.25  # match multiple heads so closer subjects shrink more
    face_use_seamless_clone: bool = True  # use Poisson blending to avoid linear mix artifacts
    face_clone_feather: float = 0.85  # mask blur ratio for seamless cloning
    head_box_horizontal_expand: float = 0.22
    head_box_vertical_expand: float = 0.38
    head_box_top_shift: float = 0.12
    head_side_chisel_strength: float = 0.28  # emphasize hairline + jaw edges
    head_center_preserve: float = 0.98  # keep central facial features intact
    head_outer_emphasis: float = 0.65  # boosts shrink weight when hair volume is large
    head_aggressive_multiplier: float = 0.9  # extra shrink applied for hair-heavy subjects
    head_aggressive_min_frac: float = 0.2  # min frame coverage to treat as hair-heavy
    head_aggressive_aspect_threshold: float = 1.04  # height/width ratio indicating hair volume
    enable_head_refinement: bool = True
    head_refine_ratio: float = 0.985
    head_refine_expand: float = 0.28
    head_refine_top_shift: float = 0.08
    head_refine_feather: float = 0.75
    head_refine_center_preserve: float = 0.85
    head_refine_max_sigma_px: int = 64  # cap Gaussian blur to keep head texture usable
    head_refine_edge_focus: float = 0.6  # controls where the edge mask ramps up
    head_refine_shell_power: float = 1.45  # higher -> tighter shell near edges
    head_refine_edge_mix: float = 0.65  # blend between shell emphasis and original donut mask
    head_refine_center_bias: float = 0.46  # vertical anchor for refinement scaling center
    head_refine_neck_guard: float = 0.32  # bottom fraction protected from shrink to avoid neck twist
    head_refine_neck_guard_power: float = 2.1  # falloff steepness for neck guard
    head_box_horizontal_expand: float = 0.22  # extra horizontal padding factor
    head_box_vertical_expand: float = 0.38  # extra vertical padding factor for hair volume
    head_box_top_shift: float = 0.12  # shift ROI upward to cover hair/veils

    enable_leg_adjustment: bool = True
    leg_lengthening_power: float = 1.14  # >1 elongates legs subtly
    leg_anchor_ratio: float = 0.24  # 0..1 fraction near hips kept stable
    leg_background_scale: float = 1.04  # scales entire lower frame to keep background consistent
    leg_pose_confidence: float = 0.25
    leg_blend_strength: float = 0.0  # set >0 only if transition needs blending
    leg_power_floor: float = 0.08  # guarantees minimum stretch delta
    leg_lower_taper: float = 1.3  # shapes vertical blend curve
    leg_fallback_ratio: float = 0.42  # fraction of frame to treat as legs when pose fails
    leg_relaxation_sigma: float = 0.8  # light smoothing after warp to avoid aliasing


@dataclass
class PromptsConfig:
    """Configuration for beauty enhancement prompts."""
    
    beauty_prompt: str = (
        "Professional wedding photo naturalization with subtle Korean idol polish and minimal edits. "
        "Geometry helpers already performed head balancing and leg refinement—accept those proportions and stabilize them instead of reshaping. "
        "Primary mission: naturalize the pre-processed preview by restoring the exact same bride and groom with razor-sharp yet gentle detail, erasing any blur, haze, or seam artifacts while honoring every identity trait. "
        "Preserve facial structure, hairstyle, makeup, clothing design, accessories, pose, lighting, and scene composition exactly as captured. Treat every woman as the original bride in the photo—match her nose, jaw, eyes, teeth, and skin tone pixel-for-pixel with zero beautified replacements. Rebuild realistic pores, eyelashes, fabric weave, and jewelry sparkle without inventing new shapes, people, or props. "
        "If the neck area, collar, or veil looks pinched from head shrinking, subtly ease that tension and keep cloth/skin continuity without changing overall proportions. "
        "For women: refine only the chin edges and hair volume that already exist; never shrink the head again or puff the cheeks. "
        "For men: keep the same jawline, eyes, and smile while ensuring suits are crisp and balanced; extend legs only when the provided geometry already indicates it. "
        "Always deliver the identical people with zero identity drift or extra subjects; a single-person photo must remain solitary. "
        "Avoid halos, glowing edges, plasticky or painterly skin, and preserve authentic sensor grain for a photorealistic, natural finish."
    )
    
    negative_prompt = (
        "pose change, body re-posing, body twisting, background change, dress change, suit change, hairstyle change, hair color change, head size increase, identity change, identity drift, new person, additional person, duplicate person, crowd, body swap, face swap, facial feature change, different person, different bride, different groom, celebrity face, internet model, bigger head, fuller cheeks, new expression, "
        "blur, soft focus, denoised skin, painterly skin, plastic skin, wax skin, airbrushed, cartoon, doll-like, uncanny valley, glowing edges, halo, shiny aura, distorted limbs, deformed hands, warped faces, perspective distortion, incorrect depth cues, "
        "cheek reshaping, nose change, eye change, lip change, eyebrow change, heavy makeup, harsh shadows, blotchy skin tone, low contrast, artifact, resolution loss, facial feature replacement"
    )
    # beauty_prompt: str = (
    #     "Gently enhance lighting for a soft, cinematic feel and natural skin tone balance. "
    #     "Improve overall color harmony and clarity while keeping the same person and identity. "
    #     "Apply subtle beauty retouching — smoother skin texture and refined proportions with realism."
    # )
    # negative_prompt=(
    #     "overedited, plastic skin, unrealistic proportions, face change, doll-like, distorted limbs"
    # )


@dataclass
class ProcessingConfig:
    """Configuration for image processing."""
    
    input_dir: str = "./input"
    output_dir: str = "./outputs"
    preview_preprocessed_only: bool = False
    preview_output_suffix: str = "_preprocessed_preview"
    preserve_original_resolution: bool = False
    upscale_filter: str = "lanczos"  # options: lanczos, bicubic, bilinear, nearest
    use_super_resolution: bool = False
    save_preprocess_snapshots: bool = True
    preprocess_snapshot_suffix: str = "_preprocessed"
    save_diffusion_snapshots: bool = True
    diffusion_snapshot_suffix: str = "_meitu"
    super_resolution_model_id: str = "CompVis/ldm-super-resolution-4x-openimages"
    super_resolution_steps: int = 75
    super_resolution_eta: float = 1.0
    super_resolution_scale: int = 4
    
    supported_extensions: List[str] = None
    output_format: str = "png"
    output_suffix: str = "_beauty_retouched"
    skip_existing_outputs: bool = True
    
    def __post_init__(self):
        if self.supported_extensions is None:
            self.supported_extensions = [
                '*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff'
            ]


@dataclass
class PostProcessingConfig:
    """Configuration for deterministic geometric and tone refinements."""
    
    enable_face_smoothing: bool = False  # disable by default to preserve eyelash/hair detail
    face_smoothing_strength: float = 0.04  # 0..1 mixing factor if re-enabled
    
    enable_leg_refinement: bool = False  # handled earlier in preprocessing for natural diffusion
    leg_lengthening_power: float = 1.12
    leg_anchor_ratio: float = 0.24
    leg_background_scale: float = 1.08
    clothing_smoothing_sigma: float = 8.0  # bilateral smoothing intensity
    
    enable_skin_tone_adjustment: bool = True
    skin_brightness_shift: float = 4.0  # LAB L-channel shift
    skin_tone_warmth_shift: float = -0.5  # a/b channel tweak for cooler fair tone
    
    face_detection_confidence: float = 0.45
    pose_detection_confidence: float = 0.35
    
    preserve_original_on_failure: bool = True  # Write original if post process fails
    
class Settings:
    """Main settings class combining all configuration."""
    
    def __init__(self):
        self.model = ModelConfig()
        self.preprocessing = PreProcessingConfig()
        self.prompts = PromptsConfig()
        self.processing = ProcessingConfig()
        self.postprocessing = PostProcessingConfig()
        
        # Create necessary directories
        self._ensure_directories()
    
    def _ensure_directories(self):
        """Ensure all required directories exist."""
        directories = [
            self.model.local_tmp_dir,
            self.model.offload_cache_dir,
            self.processing.output_dir
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
    
    def get_device_memory_config(self, num_gpus: int) -> Dict[int, str]:
        """Get device memory configuration for given number of GPUs."""
        return {i: self.model.max_memory_per_gpu for i in range(num_gpus)}
    
    def meitu_file_exists(self) -> bool:
        """Check if MeiTu model file exists."""
        return os.path.exists(self.model.meitu_file)

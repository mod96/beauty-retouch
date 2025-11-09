"""
Deterministic geometric and tone refinements applied after diffusion output.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from ..config.settings import PostProcessingConfig

logger = logging.getLogger(__name__)

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - OpenCV is optional at runtime
    cv2 = None
    logger.warning("OpenCV (cv2) not available. Post-processing will be skipped.")

try:
    import mediapipe as mp  # type: ignore
except ImportError:  # pragma: no cover - MediaPipe is optional at runtime
    mp = None
    if cv2 is not None:
        logger.warning(
            "MediaPipe not available. Face/pose aware geometric adjustments will be skipped."
        )


@dataclass
class PoseInfo:
    """Pose landmarks and segmentation data for a single frame."""
    
    hips_y: Optional[int] = None
    feet_y: Optional[int] = None
    segmentation_mask: Optional[np.ndarray] = None

    @property
    def has_leg_region(self) -> bool:
        return (
            self.hips_y is not None
            and self.feet_y is not None
            and self.feet_y - self.hips_y > 32
        )


class PostProcessor:
    """Applies subtle geometric and tone adjustments to diffusion outputs."""
    
    def __init__(self, config: PostProcessingConfig):
        self.config = config
        self._pose_estimator = None
        self._face_detector = None
        self._pose_module = None
        self._face_module = None
        
        if cv2 is None:
            logger.info("PostProcessor disabled: OpenCV dependency missing.")
            return
        
        if mp is not None:
            try:
                self._pose_module = mp.solutions.pose
                self._face_module = mp.solutions.face_detection
                
                self._pose_estimator = self._pose_module.Pose(
                    static_image_mode=True,
                    model_complexity=2,
                    enable_segmentation=True,
                    min_detection_confidence=self.config.pose_detection_confidence,
                    min_tracking_confidence=0.5,
                )
                self._face_detector = self._face_module.FaceDetection(
                    model_selection=1,
                    min_detection_confidence=self.config.face_detection_confidence,
                )
                logger.info("PostProcessor initialized with MediaPipe support.")
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning(
                    "Failed to initialize MediaPipe modules. "
                    "Geometric adjustments will be skipped: %s",
                    exc,
                )
                self._pose_estimator = None
                self._face_detector = None
        else:
            logger.info(
                "MediaPipe not installed. Using tone-only post-processing fallback."
            )
    
    def __del__(self):  # pragma: no cover - resource cleanup best effort
        try:
            if self._pose_estimator:
                self._pose_estimator.close()
            if self._face_detector:
                self._face_detector.close()
        except Exception:
            pass
    
    def apply(self, image: Image.Image) -> Image.Image:
        """Apply configured post-processing steps and return a PIL image."""
        if cv2 is None:
            return image
        
        np_image = np.array(image.convert("RGB"))
        bgr_image = cv2.cvtColor(np_image, cv2.COLOR_RGB2BGR)
        
        try:
            pose_info = self._analyze_pose(np_image)
            face_boxes = self._detect_faces(np_image)
            
            if self.config.enable_skin_tone_adjustment:
                bgr_image = self._adjust_skin_tone(bgr_image, pose_info, face_boxes)
            
            if self.config.enable_face_smoothing and face_boxes:
                bgr_image = self._smooth_faces(bgr_image, face_boxes)

            if self.config.enable_leg_refinement and pose_info.has_leg_region:
                bgr_image = self._lengthen_legs(bgr_image, pose_info)
                bgr_image = self._smooth_clothing(bgr_image, pose_info)
            
        except Exception as exc:
            logger.warning("Post-processing failed: %s", exc, exc_info=True)
            if self.config.preserve_original_on_failure:
                return image
            raise
        
        rgb_result = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb_result)
    
    # === pose & face helpers ===================================================
    
    def _analyze_pose(self, rgb_image: np.ndarray) -> PoseInfo:
        if self._pose_estimator is None:
            return PoseInfo()
        
        results = self._pose_estimator.process(rgb_image)
        pose_info = PoseInfo()
        
        if results.segmentation_mask is not None:
            pose_info.segmentation_mask = results.segmentation_mask
        
        if not results.pose_landmarks:
            return pose_info
        
        height, _ = rgb_image.shape[:2]
        
        hips = []
        feet = []
        landmark_ids = self._pose_module.PoseLandmark  # type: ignore[attr-defined]
        for idx in (landmark_ids.LEFT_HIP.value, landmark_ids.RIGHT_HIP.value):
            landmark = results.pose_landmarks.landmark[idx]
            if 0.0 <= landmark.y <= 1.0:
                hips.append(int(landmark.y * height))
        for idx in (
            landmark_ids.LEFT_ANKLE.value,
            landmark_ids.RIGHT_ANKLE.value,
            landmark_ids.LEFT_HEEL.value,
            landmark_ids.RIGHT_HEEL.value,
            landmark_ids.LEFT_FOOT_INDEX.value,
            landmark_ids.RIGHT_FOOT_INDEX.value,
        ):
            landmark = results.pose_landmarks.landmark[idx]
            if 0.0 <= landmark.y <= 1.0:
                feet.append(int(landmark.y * height))
        
        if hips:
            pose_info.hips_y = max(0, min(height - 2, min(hips)))
        if feet:
            pose_info.feet_y = max(0, min(height - 1, max(feet)))
        
        return pose_info
    
    def _detect_faces(self, rgb_image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        if self._face_detector is None:
            return []
        
        detections = self._face_detector.process(rgb_image).detections
        if not detections:
            return []
        
        height, width = rgb_image.shape[:2]
        boxes: List[Tuple[int, int, int, int]] = []
        
        for detection in detections:
            location = detection.location_data
            if location is None or location.relative_bounding_box is None:
                continue
            rel_box = location.relative_bounding_box
            x0 = int(rel_box.xmin * width)
            y0 = int(rel_box.ymin * height)
            w = int(rel_box.width * width)
            h = int(rel_box.height * height)
            if w <= 0 or h <= 0:
                continue
            boxes.append(self._expand_box((x0, y0, x0 + w, y0 + h), width, height))
        
        return boxes
    
    def _expand_box(
        self,
        box: Tuple[int, int, int, int],
        width: int,
        height: int,
        padding_ratio: float = 0.08,
    ) -> Tuple[int, int, int, int]:
        x0, y0, x1, y1 = box
        w = x1 - x0
        h = y1 - y0
        pad_w = int(w * padding_ratio)
        pad_h = int(h * (padding_ratio + 0.02))
        nx0 = max(0, x0 - pad_w)
        ny0 = max(0, y0 - pad_h)
        nx1 = min(width, x1 + pad_w)
        ny1 = min(height, y1 + pad_h)
        if nx1 <= nx0 or ny1 <= ny0:
            return box
        return nx0, ny0, nx1, ny1
    
    # === tone and smoothing ====================================================
    
    def _adjust_skin_tone(
        self,
        image: np.ndarray,
        pose_info: PoseInfo,
        face_boxes: Sequence[Tuple[int, int, int, int]],
    ) -> np.ndarray:
        lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2Lab).astype(np.float32)
        L, A, B = cv2.split(lab_image)
        
        L += self.config.skin_brightness_shift
        A += self.config.skin_tone_warmth_shift
        B += self.config.skin_tone_warmth_shift * 0.6
        
        # Clamp values
        L = np.clip(L, 0, 255)
        A = np.clip(A, 0, 255)
        B = np.clip(B, 0, 255)
        
        adjusted = cv2.merge([L, A, B]).astype(np.uint8)
        adjusted = cv2.cvtColor(adjusted, cv2.COLOR_Lab2BGR)
        
        mask = self._create_skin_mask(image.shape[:2], pose_info, face_boxes)
        if mask is None:
            return adjusted
        
        mask_blurred = cv2.GaussianBlur(mask, (0, 0), sigmaX=5, sigmaY=5)
        mask_3c = mask_blurred[..., None]
        return (adjusted * mask_3c + image * (1.0 - mask_3c)).astype(np.uint8)
    
    def _create_skin_mask(
        self,
        shape: Tuple[int, int],
        pose_info: PoseInfo,
        face_boxes: Sequence[Tuple[int, int, int, int]],
    ) -> Optional[np.ndarray]:
        height, width = shape
        mask = np.zeros((height, width), dtype=np.float32)
        has_any = False
        
        if pose_info.segmentation_mask is not None:
            mask = np.maximum(mask, pose_info.segmentation_mask.astype(np.float32))
            has_any = True
        
        for x0, y0, x1, y1 in face_boxes:
            if y1 <= y0 or x1 <= x0:
                continue
            face_mask = self._face_soft_mask((y1 - y0, x1 - x0))
            mask_region = mask[y0:y1, x0:x1]
            mask[y0:y1, x0:x1] = np.maximum(mask_region, face_mask)
            has_any = True
        
        if not has_any:
            return None
        
        return np.clip(mask, 0.0, 1.0)
    
    def _smooth_faces(
        self, image: np.ndarray, face_boxes: Sequence[Tuple[int, int, int, int]]
    ) -> np.ndarray:
        if self.config.face_smoothing_strength <= 0.0:
            return image
        
        output = image.copy()
        blend = np.clip(self.config.face_smoothing_strength, 0.0, 1.0)
        
        for (x0, y0, x1, y1) in face_boxes:
            roi = output[y0:y1, x0:x1]
            if roi.size == 0:
                continue
            smooth = cv2.bilateralFilter(roi, d=0, sigmaColor=25, sigmaSpace=9)
            face_mask = self._face_soft_mask((roi.shape[0], roi.shape[1]))[..., None]
            blended = (
                smooth.astype(np.float32) * (face_mask * blend)
                + roi.astype(np.float32) * (1.0 - face_mask * blend)
            ).astype(np.uint8)
            output[y0:y1, x0:x1] = blended
        
        return output
    
    def _smooth_clothing(self, image: np.ndarray, pose_info: PoseInfo) -> np.ndarray:
        if pose_info.segmentation_mask is None or self.config.clothing_smoothing_sigma <= 0.0:
            return image
        
        hips = pose_info.hips_y or 0
        feet = pose_info.feet_y or image.shape[0]
        hips = max(0, min(image.shape[0] - 2, hips))
        feet = max(hips + 1, min(image.shape[0] - 1, feet))
        
        if feet - hips < 24:
            return image
        
        roi = image[hips:feet, :]
        filtered = cv2.bilateralFilter(
            roi,
            d=0,
            sigmaColor=self.config.clothing_smoothing_sigma,
            sigmaSpace=13,
        )
        
        mask = pose_info.segmentation_mask[hips:feet, :].astype(np.float32)
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=4, sigmaY=4)
        mask = mask[..., None]
        
        image[hips:feet, :] = (filtered * mask + roi * (1.0 - mask)).astype(np.uint8)
        return image
    
    # === geometric adjustments =================================================
    
    def _lengthen_legs(self, image: np.ndarray, pose_info: PoseInfo) -> np.ndarray:
        hips = pose_info.hips_y
        feet = pose_info.feet_y
        if hips is None or feet is None or feet - hips < 24:
            return image
        
        roi = image[hips:feet, :]
        height = roi.shape[0]
        width = roi.shape[1]

        power = max(1.0, self.config.leg_lengthening_power)
        anchor_ratio = np.clip(getattr(self.config, "leg_anchor_ratio", 0.3), 0.0, 0.9)
        anchor_rows = int(height * anchor_ratio)
        anchor_rows = min(max(anchor_rows, 0), max(0, height - 2))

        map_x = np.repeat(
            np.linspace(0.0, width - 1, width, dtype=np.float32)[None, :],
            height,
            axis=0,
        )
        map_y = np.zeros((height, width), dtype=np.float32)

        if anchor_rows > 0:
            top_coords = np.arange(anchor_rows, dtype=np.float32)
            map_y[:anchor_rows, :] = top_coords[:, None]

        lower_count = height - anchor_rows
        if lower_count <= 1:
            return image

        lower_rel = np.linspace(0.0, 1.0, lower_count, dtype=np.float32)[:, None]
        stretched_rel = np.power(lower_rel, power)
        lower_map = anchor_rows + stretched_rel * float(lower_count - 1)
        map_y[anchor_rows:, :] = lower_map

        stretched = cv2.remap(
            roi,
            map_x,
            map_y,
            interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )

        # Feather transition at anchor to avoid visible seams
        if anchor_rows > 2:
            blend_height = min(16, anchor_rows)
            blend_start = anchor_rows - blend_height
            blend = np.linspace(0.0, 1.0, blend_height, dtype=np.float32)[:, None, None]
            identity_section = roi[blend_start:anchor_rows, :]
            transformed_section = stretched[blend_start:anchor_rows, :]
            stretched[blend_start:anchor_rows, :] = (
                transformed_section * (1.0 - blend) + identity_section * blend
            )

        background_scale = max(1.0, getattr(self.config, "leg_background_scale", 1.0))
        if background_scale > 1.001:
            scaled_height = int(round(height * background_scale))
            scaled = cv2.resize(
                stretched,
                (width, scaled_height),
                interpolation=cv2.INTER_CUBIC,
            )
            extra = scaled_height - height
            if extra > 0:
                top_crop = int(extra * anchor_ratio)
                top_crop = max(0, min(extra, top_crop))
                start = top_crop
                end = start + height
                stretched = scaled[start:end, :]

        image[hips:feet, :] = stretched
        return image

    def _face_soft_mask(self, shape: Tuple[int, int]) -> np.ndarray:
        height, width = shape
        if height <= 0 or width <= 0:
            return np.zeros((max(1, height), max(1, width)), dtype=np.float32)
        mask = np.zeros((height, width), dtype=np.float32)
        center = (width // 2, height // 2)
        axes = (
            max(6, int(width * 0.45)),
            max(6, int(height * 0.55)),
        )
        cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
        sigma = max(1, int(min(height, width) * 0.2))
        return np.clip(cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma), 0.0, 1.0)

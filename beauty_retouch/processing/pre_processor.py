"""Pre-processing utilities applied before diffusion inference."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from ..config.settings import PreProcessingConfig

logger = logging.getLogger(__name__)

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - OpenCV is optional at runtime
    cv2 = None
    logger.warning("OpenCV (cv2) not available. Pre-processing will be skipped.")

try:
    import mediapipe as mp  # type: ignore
except ImportError:  # pragma: no cover - MediaPipe is optional at runtime
    mp = None
    if cv2 is not None:
        logger.warning("MediaPipe not available. Face shrink pre-processing disabled.")


@dataclass
class PoseInfo:
    hips_y: Optional[int] = None
    feet_y: Optional[int] = None

    @property
    def has_leg_region(self) -> bool:
        return (
            self.hips_y is not None
            and self.feet_y is not None
            and self.feet_y - self.hips_y > 32
        )


class PreProcessor:
    """Applies geometric adjustments before sending images to the diffusion model."""
    
    def __init__(self, config: PreProcessingConfig):
        self.config = config
        self._face_detector = None
        self._face_module = None
        self._pose_estimator = None
        self._pose_module = None
        
        if cv2 is None or mp is None:
            logger.info("PreProcessor unavailable: missing OpenCV or MediaPipe dependency.")
            return

        if self.config.enable_face_shrink:
            try:
                self._face_module = mp.solutions.face_detection
                self._face_detector = self._face_module.FaceDetection(
                    model_selection=1,
                    min_detection_confidence=self.config.face_detection_confidence,
                )
                logger.info("PreProcessor initialized with face detection support.")
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Failed to initialize pre-processing face detector: %s", exc)
                self._face_detector = None

        if self.config.enable_leg_adjustment:
            try:
                self._pose_module = mp.solutions.pose
                self._pose_estimator = self._pose_module.Pose(
                    static_image_mode=True,
                    model_complexity=1,
                    enable_segmentation=False,
                    min_detection_confidence=self.config.leg_pose_confidence,
                    min_tracking_confidence=0.5,
                )
                logger.info("PreProcessor initialized with leg pose support.")
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning(
                    "Failed to initialize pre-processing pose estimator: %s",
                    exc,
                )
                self._pose_estimator = None

    def __del__(self):  # pragma: no cover - best effort cleanup
        try:
            if self._face_detector:
                self._face_detector.close()
            if self._pose_estimator:
                self._pose_estimator.close()
        except Exception:
            pass
    
    def apply(self, image: Image.Image) -> Image.Image:
        if cv2 is None:
            return image
        
        rgb_array = np.array(image.convert("RGB"))
        bgr_image = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)

        boxes: List[Tuple[Tuple[int, int, int, int], Optional[float], Optional[float]]] = []
        if self._face_detector:
            boxes = self._detect_faces(rgb_array)
            if boxes:
                bgr_image = self._shrink_faces(bgr_image, boxes)
                if self.config.enable_head_refinement:
                    bgr_image = self._refine_head_proportions(bgr_image, [b[0] for b in boxes])

        if self.config.enable_leg_adjustment:
            pose_info = self._analyze_pose(rgb_array)
            if pose_info.has_leg_region:
                bgr_image = self._lengthen_legs(bgr_image, pose_info)

        rgb_result = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb_result)
    
    def _detect_faces(
        self, rgb_image: np.ndarray
    ) -> List[Tuple[Tuple[int, int, int, int], Optional[float], Optional[float]]]:
        detections = self._face_detector.process(rgb_image).detections
        if not detections:
            return []

        height, width = rgb_image.shape[:2]
        boxes: List[Tuple[Tuple[int, int, int, int], Optional[float], Optional[float]]] = []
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
            roll = self._estimate_roll(location)
            frontality = self._estimate_frontality(rel_box, location)
            boxes.append(
                (
                    self._expand_box((x0, y0, x0 + w, y0 + h), width, height),
                    roll,
                    frontality,
                )
            )
        return boxes
    
    def _expand_box(
        self,
        box: Tuple[int, int, int, int],
        width: int,
        height: int,
        padding_ratio: float = 0.12,
    ) -> Tuple[int, int, int, int]:
        x0, y0, x1, y1 = box
        w = x1 - x0
        h = y1 - y0
        horiz_ratio = float(getattr(self.config, "head_box_horizontal_expand", padding_ratio))
        vert_ratio = float(getattr(self.config, "head_box_vertical_expand", padding_ratio + 0.02))
        shift_ratio = float(getattr(self.config, "head_box_top_shift", 0.0))

        pad_w = int(w * max(0.0, horiz_ratio))
        pad_top = int(h * max(0.0, vert_ratio + shift_ratio))
        pad_bottom = int(h * max(0.0, vert_ratio - shift_ratio))

        nx0 = max(0, x0 - pad_w)
        ny0 = max(0, y0 - pad_top)
        nx1 = min(width, x1 + pad_w)
        ny1 = min(height, y1 + pad_bottom)
        if nx1 <= nx0 or ny1 <= ny0:
            return box
        return nx0, ny0, nx1, ny1
    
    def _shrink_faces(
        self,
        image: np.ndarray,
        face_boxes: Sequence[Tuple[Tuple[int, int, int, int], Optional[float], Optional[float]]],
    ) -> np.ndarray:
        base_scale = np.clip(self.config.face_shrink_ratio, 0.85, 1.0)
        if np.isclose(base_scale, 1.0):
            return image

        output = image.copy()
        height, width = image.shape[:2]
        min_frac = max(0.0, float(self.config.min_face_fraction))
        max_frac = max(min_frac + 1e-3, float(self.config.max_face_fraction))
        max_rotation = abs(float(self.config.max_rotation_degrees))

        focus_strength = np.clip(getattr(self.config, "head_focus_intensity", 1.0), 0.4, 1.5)
        outer_emphasis = np.clip(getattr(self.config, "head_outer_emphasis", 0.0), 0.0, 2.0)
        aggressive_multiplier = np.clip(
            getattr(self.config, "head_aggressive_multiplier", 1.0), 0.7, 1.0
        )
        size_strength = np.clip(getattr(self.config, "head_size_balance_strength", 0.0), 0.0, 1.0)
        perspective_anchor = np.clip(getattr(self.config, "perspective_anchor", 0.5), 0.1, 0.9)
        perspective_strength = np.clip(getattr(self.config, "perspective_strength", 0.0), 0.0, 0.6)

        areas = [
            max(1, (box[0][2] - box[0][0]) * (box[0][3] - box[0][1]))
            for box in face_boxes
        ]
        median_area = float(np.median(areas)) if areas else None

        for box, roll, frontality in face_boxes:
            x0, y0, x1, y1 = box
            roi = output[y0:y1, x0:x1]
            if roi.size == 0 or roi.shape[0] < 32 or roi.shape[1] < 32:
                continue

            hair_heavy = self._is_hair_heavy(box, width, height)
            effective_base = base_scale
            if hair_heavy and aggressive_multiplier < 1.0:
                effective_base *= aggressive_multiplier

            frac = max((x1 - x0) / max(1, width), (y1 - y0) / max(1, height))
            if frac <= min_frac:
                continue

            if roll is not None and max_rotation > 0.0 and abs(roll) > max_rotation:
                continue

            weight = min(1.0, (frac - min_frac) / (max_frac - min_frac))
            if frontality is not None:
                min_frontality = max(0.0, float(self.config.face_frontality_threshold))
                if frontality < min_frontality:
                    continue
                denom = max(1e-3, 1.0 - min_frontality)
                normalized = np.clip((frontality - min_frontality) / denom, 0.0, 1.0)
                weight *= 0.5 + 0.5 * normalized

            if hair_heavy and outer_emphasis > 0.0:
                weight *= 1.0 + outer_emphasis

            if perspective_strength > 0.0:
                center_y = ((y0 + y1) / 2.0) / max(1, height)
                if center_y >= perspective_anchor:
                    perspective_boost = 1.0 + (center_y - perspective_anchor) * perspective_strength
                else:
                    perspective_boost = 1.0 - min(perspective_anchor - center_y, 0.25) * (perspective_strength * 0.6)
                weight *= np.clip(perspective_boost, 0.6, 1.6)

            if size_strength > 0.0 and median_area and median_area > 0.0:
                box_area = max(1, (x1 - x0) * (y1 - y0))
                rel_area = box_area / median_area
                size_boost = 1.0 + (rel_area - 1.0) * size_strength
                weight *= np.clip(size_boost, 0.6, 1.8)

            weight = np.clip(weight, 0.0, 1.5)
            scale = 1.0 - (1.0 - effective_base) * weight * focus_strength
            if scale >= 0.995:  # practically unchanged
                continue

            center = (roi.shape[1] / 2.0, roi.shape[0] / 2.0)
            transform = cv2.getRotationMatrix2D(center, 0, scale)
            shrunk = cv2.warpAffine(
                roi,
                transform,
                (roi.shape[1], roi.shape[0]),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            mask = self._face_blend_mask(roi.shape[:2])
            output = self._composite_face_patch(
                output,
                shrunk,
                mask,
                x0,
                y0,
                x1,
                y1,
            )
        return output

    def _face_blend_mask(self, shape: Tuple[int, int]) -> np.ndarray:
        height, width = shape
        if height <= 0 or width <= 0:
            return np.zeros((max(1, height), max(1, width), 1), dtype=np.float32)

        mask = np.zeros((height, width), dtype=np.float32)
        center = (width // 2, height // 2)
        expand = np.clip(getattr(self.config, "head_mask_expand", 0.0), -0.15, 0.35)
        major = np.clip(0.46 + expand, 0.2, 0.95)
        minor = np.clip(0.52 + expand, 0.25, 0.95)
        axes = (
            max(8, int(width * major)),
            max(8, int(height * minor)),
        )
        axes = (
            min(axes[0], width - 1),
            min(axes[1], height - 1),
        )
        cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
        sigma = max(1, int(min(height, width) * 0.18))
        softened = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma)
        softened = np.clip(softened, 0.0, 1.0)

        focus_mask = self._head_focus_mask((height, width))
        if focus_mask.size:
            focus_mask = np.clip(focus_mask, 0.0, 1.0)
            focus_bias = np.clip(getattr(self.config, "head_focus_bias", 0.5), 0.0, 1.0)
            intensity = np.clip(getattr(self.config, "head_focus_intensity", 1.0), 0.6, 1.6)
            profile = focus_bias + (1.0 - focus_bias) * focus_mask
            softened *= profile

        side_strength = np.clip(getattr(self.config, "head_side_chisel_strength", 0.0), 0.0, 1.0)
        if side_strength > 1e-3:
            side_mask = self._head_side_mask((height, width))
            center_preserve = np.clip(getattr(self.config, "head_center_preserve", 0.6), 0.3, 1.0)
            side_profile = center_preserve + (1.0 - center_preserve) * side_mask
            softened *= (1.0 - side_strength) + side_strength * side_profile

        global_floor = np.clip(getattr(self.config, "head_global_floor", 0.0), 0.0, 0.95)
        softened = global_floor + (1.0 - global_floor) * softened

        intensity = np.clip(getattr(self.config, "head_focus_intensity", 1.0), 0.4, 1.6)
        softened = np.clip(softened * intensity, 0.0, 1.0)
        max_val = float(softened.max())
        if max_val > 1e-6:
            softened /= max_val

        return softened[..., None]

    def _head_focus_mask(self, shape: Tuple[int, int]) -> np.ndarray:
        height, width = shape
        if height <= 0 or width <= 0:
            return np.zeros((max(1, height), max(1, width)), dtype=np.float32)

        top_ratio = np.clip(getattr(self.config, "hair_focus_ratio", 0.3), 0.05, 0.5)
        bottom_ratio = np.clip(getattr(self.config, "chin_focus_ratio", 0.35), 0.05, 0.6)
        softness = np.clip(getattr(self.config, "head_focus_softness", 1.0), 0.5, 4.0)

        y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        top_profile = np.exp(-np.square(y / max(1e-3, top_ratio)))
        bottom_profile = np.exp(-np.square((1.0 - y) / max(1e-3, bottom_ratio)))
        vertical = np.clip(top_profile + bottom_profile, 0.0, 1.0)
        vertical = np.power(vertical, softness)

        if vertical.max() > 1e-6:
            vertical /= vertical.max()

        mask = np.repeat(vertical, width, axis=1)
        return mask

    def _is_hair_heavy(
        self,
        box: Tuple[int, int, int, int],
        width: int,
        height: int,
    ) -> bool:
        x0, y0, x1, y1 = box
        w = max(1, x1 - x0)
        h = max(1, y1 - y0)
        frac = max(w / max(1, width), h / max(1, height))
        min_frac = np.clip(getattr(self.config, "head_aggressive_min_frac", 0.25), 0.05, 0.5)
        aspect = h / float(w)
        aspect_threshold = np.clip(
            getattr(self.config, "head_aggressive_aspect_threshold", 1.05),
            1.0,
            2.0,
        )
        if frac >= min_frac or aspect >= aspect_threshold:
            return True
        hair_top_margin = y0 / max(1, height)
        return hair_top_margin <= 0.12

    def _refine_head_proportions(
        self,
        image: np.ndarray,
        face_boxes: Sequence[Tuple[int, int, int, int]],
    ) -> np.ndarray:
        ratio = np.clip(getattr(self.config, "head_refine_ratio", 0.95), 0.85, 0.995)
        if np.isclose(ratio, 1.0):
            return image

        output = image.copy()
        for box in face_boxes:
            expanded = self._expand_head_box_refine(box, image.shape[:2])
            x0, y0, x1, y1 = expanded
            roi = output[y0:y1, x0:x1]
            if roi.size == 0 or roi.shape[0] < 48 or roi.shape[1] < 48:
                continue

            center_bias = np.clip(
                getattr(self.config, "head_refine_center_bias", 0.5), 0.3, 0.7
            )
            center = (roi.shape[1] / 2.0, roi.shape[0] * center_bias)
            transform = cv2.getRotationMatrix2D(center, 0, ratio)
            shrunk = cv2.warpAffine(
                roi,
                transform,
                (roi.shape[1], roi.shape[0]),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            mask = self._head_refine_mask(roi.shape[:2])
            output = self._apply_head_patch(output, shrunk, mask, (x0, y0, x1, y1))
        return output

    def _expand_head_box_refine(
        self,
        box: Tuple[int, int, int, int],
        image_shape: Tuple[int, int],
    ) -> Tuple[int, int, int, int]:
        height, width = image_shape
        x0, y0, x1, y1 = box
        w = x1 - x0
        h = y1 - y0
        expand = max(0.0, float(getattr(self.config, "head_refine_expand", 0.3)))
        top_shift = float(getattr(self.config, "head_refine_top_shift", 0.08))
        expand_w = int(w * expand)
        expand_top = int(h * (expand + top_shift))
        expand_bottom = int(h * max(0.0, expand - top_shift * 0.4))
        nx0 = max(0, x0 - expand_w)
        ny0 = max(0, y0 - expand_top)
        nx1 = min(width, x1 + expand_w)
        ny1 = min(height, y1 + expand_bottom)
        if nx1 <= nx0 or ny1 <= ny0:
            return box
        return nx0, ny0, nx1, ny1

    def _head_refine_mask(self, shape: Tuple[int, int]) -> np.ndarray:
        height, width = shape
        mask = np.zeros((height, width), dtype=np.float32)
        center = (width // 2, height // 2)
        axes = (
            max(12, int(width * 0.48)),
            max(12, int(height * 0.58)),
        )
        cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
        inner = np.zeros_like(mask)
        inner_axes = (
            max(6, int(axes[0] * 0.6)),
            max(6, int(axes[1] * 0.6)),
        )
        cv2.ellipse(inner, center, inner_axes, 0, 0, 360, 1.0, -1)

        center_preserve = np.clip(
            getattr(self.config, "head_refine_center_preserve", 0.85), 0.4, 0.98
        )
        donut_mask = np.clip(mask - center_preserve * inner, 0.0, 1.0)
        if donut_mask.max() > 1e-6:
            donut_mask /= donut_mask.max()

        # Build an explicit shell mask that ramps up near the ellipse boundary
        yy, xx = np.ogrid[:height, :width]
        norm_x = (xx - center[0]) / max(1.0, axes[0])
        norm_y = (yy - center[1]) / max(1.0, axes[1])
        radius = np.sqrt(norm_x * norm_x + norm_y * norm_y)
        edge_focus = np.clip(
            getattr(self.config, "head_refine_edge_focus", 0.6), 0.2, 0.95
        )
        denom = max(1e-3, 1.0 - edge_focus)
        shell = np.clip((radius - edge_focus) / denom, 0.0, 1.0)
        shell_power = np.clip(
            getattr(self.config, "head_refine_shell_power", 1.4), 0.4, 4.0
        )
        shell = np.power(shell, shell_power)
        shell = np.clip(shell * mask, 0.0, 1.0)

        edge_mix = np.clip(getattr(self.config, "head_refine_edge_mix", 0.65), 0.0, 1.0)
        blended = np.clip(
            edge_mix * shell + (1.0 - edge_mix) * donut_mask,
            0.0,
            1.0,
        )

        feather = np.clip(getattr(self.config, "head_refine_feather", 0.75), 0.15, 0.98)
        min_dim = max(1, min(height, width))
        sigma = max(1, int(min_dim * feather * 0.22))
        max_sigma_px = int(max(3, getattr(self.config, "head_refine_max_sigma_px", 64)))
        sigma = min(sigma, max_sigma_px)

        softened = cv2.GaussianBlur(blended, (0, 0), sigmaX=sigma, sigmaY=sigma)
        neck_guard = np.clip(
            getattr(self.config, "head_refine_neck_guard", 0.0), 0.0, 0.8
        )
        if neck_guard > 1e-3:
            guard_power = np.clip(
                getattr(self.config, "head_refine_neck_guard_power", 2.0), 0.5, 6.0
            )
            y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
            guard_zone = np.clip((1.0 - y) / max(1e-3, neck_guard), 0.0, 1.0)
            guard_profile = np.power(guard_zone, guard_power)
            softened *= guard_profile
            blended *= guard_profile

        final = np.clip(
            0.65 * softened + 0.35 * blended,
            0.0,
            1.0,
        )
        if final.max() > 1e-6:
            final /= final.max()
        return final[..., None]

    def _apply_head_patch(
        self,
        image: np.ndarray,
        shrunk: np.ndarray,
        mask: np.ndarray,
        box: Tuple[int, int, int, int],
    ) -> np.ndarray:
        x0, y0, x1, y1 = box
        if mask.size == 0:
            image[y0:y1, x0:x1] = shrunk
            return image
        mask_gray = (mask.squeeze() * 255.0).astype(np.uint8)
        center = (int((x0 + x1) / 2), int((y0 + y1) / 2))
        try:
            return cv2.seamlessClone(
                shrunk,
                image,
                mask_gray,
                center,
                cv2.NORMAL_CLONE,
            )
        except cv2.error:
            patch = (
                shrunk.astype(np.float32) * mask
                + image[y0:y1, x0:x1].astype(np.float32) * (1.0 - mask)
            ).astype(np.uint8)
            image[y0:y1, x0:x1] = patch
            return image

    def _head_side_mask(self, shape: Tuple[int, int]) -> np.ndarray:
        height, width = shape
        if height <= 0 or width <= 0:
            return np.zeros((max(1, height), max(1, width)), dtype=np.float32)

        side_strength = np.clip(getattr(self.config, "head_side_chisel_strength", 0.0), 0.0, 1.0)
        if side_strength <= 1e-3:
            return np.ones((height, width), dtype=np.float32)

        x = np.linspace(-1.0, 1.0, width, dtype=np.float32)
        profile = np.abs(x)
        power = 1.0 + side_strength * 2.5
        profile = np.power(profile, power)
        if np.max(profile) > 1e-6:
            profile /= np.max(profile)
        profile = np.clip(profile, 0.0, 1.0)
        mask = np.repeat(profile[None, :], height, axis=0)
        return mask

    def _composite_face_patch(
        self,
        output: np.ndarray,
        shrunk: np.ndarray,
        mask: np.ndarray,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
    ) -> np.ndarray:
        use_clone = bool(getattr(self.config, "face_use_seamless_clone", False))
        if use_clone and cv2 is not None:
            mask_gray = mask.squeeze()
            if mask_gray.ndim == 2:
                pass
            else:
                mask_gray = mask_gray.reshape(mask_gray.shape[0], mask_gray.shape[1])
            mask_gray = np.clip(mask_gray, 0.0, 1.0)
            mask_uint8 = (mask_gray * 255.0).astype(np.uint8)
            if mask_uint8.max() == 0:
                output[y0:y1, x0:x1] = shrunk
                return output
            feather = np.clip(getattr(self.config, "face_clone_feather", 0.0), 0.0, 1.0)
            if feather > 0.0:
                blur = max(1, int(min(mask_uint8.shape) * feather))
                if blur % 2 == 0:
                    blur += 1
                mask_uint8 = cv2.GaussianBlur(mask_uint8, (blur, blur), 0)
            center = (int((x0 + x1) / 2), int((y0 + y1) / 2))
            try:
                output = cv2.seamlessClone(
                    shrunk,
                    output,
                    mask_uint8,
                    center,
                    cv2.NORMAL_CLONE,
                )
                return output
            except cv2.error:
                logger.debug("Seamless clone failed; falling back to direct paste.", exc_info=True)

        output[y0:y1, x0:x1] = shrunk
        return output

    def _analyze_pose(self, rgb_image: np.ndarray) -> PoseInfo:
        height = rgb_image.shape[0]
        if self._pose_estimator is None:
            return self._pose_fallback(height)

        results = self._pose_estimator.process(rgb_image)
        pose_info = PoseInfo()
        if not results.pose_landmarks:
            return self._pose_fallback(height)
        landmark_ids = self._pose_module.PoseLandmark  # type: ignore[attr-defined]

        hips: List[int] = []
        feet: List[int] = []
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

        if not pose_info.has_leg_region:
            return self._pose_fallback(height)
        return pose_info

    def _pose_fallback(self, height: int) -> PoseInfo:
        fallback_ratio = np.clip(getattr(self.config, "leg_fallback_ratio", 0.0), 0.0, 0.9)
        if fallback_ratio <= 0.0:
            return PoseInfo()
        hips = int(height * (1.0 - fallback_ratio))
        hips = max(0, min(height - 3, hips))
        feet = height - 1
        if feet - hips < 24:
            return PoseInfo()
        return PoseInfo(hips_y=hips, feet_y=feet)

    def _lengthen_legs(self, image: np.ndarray, pose_info: PoseInfo) -> np.ndarray:
        hips = pose_info.hips_y
        feet = pose_info.feet_y
        if hips is None or feet is None or feet - hips < 24:
            return image

        roi = image[hips:feet, :]
        height = roi.shape[0]
        width = roi.shape[1]
        if height <= 2 or width <= 2:
            return image

        config_power = max(1.0, getattr(self.config, "leg_lengthening_power", 1.0))
        roi_fraction = height / max(1.0, float(image.shape[0]))
        intensity = np.clip(roi_fraction / 0.72, 0.4, 1.0)
        min_delta = np.clip(getattr(self.config, "leg_power_floor", 0.0), 0.0, 0.4)
        effective_delta = max((config_power - 1.0) * intensity, min_delta)
        power = 1.0 + effective_delta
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
        eased = np.power(lower_rel, power)
        stretched_rel = 0.35 * lower_rel + 0.65 * eased
        lower_map = anchor_rows + stretched_rel * float(lower_count - 1)
        map_y[anchor_rows:, :] = lower_map

        stretched = cv2.remap(
            roi,
            map_x,
            map_y,
            interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )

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

        blend_strength = np.clip(getattr(self.config, "leg_blend_strength", 0.0), 0.0, 1.0)
        if blend_strength > 1e-3:
            taper = np.clip(getattr(self.config, "leg_lower_taper", 1.0), 1.0, 2.5)
            vertical_mask = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
            vertical_mask = np.power(vertical_mask, taper)
            mix = np.clip(vertical_mask * blend_strength, 0.0, 1.0)
            stretched = (
                stretched.astype(np.float32) * mix
                + roi.astype(np.float32) * (1.0 - mix)
            ).astype(np.uint8)

        relax_sigma = max(0.0, float(getattr(self.config, "leg_relaxation_sigma", 0.0)))
        if relax_sigma > 1e-3:
            stretched = cv2.GaussianBlur(stretched, (0, 0), sigmaX=relax_sigma, sigmaY=relax_sigma)

        image[hips:feet, :] = stretched
        return image

    def _estimate_roll(self, location_data) -> Optional[float]:
        if location_data is None or not location_data.relative_keypoints:
            return None
        keypoints = location_data.relative_keypoints
        if len(keypoints) < 2:
            return None
        left_eye = keypoints[0]
        right_eye = keypoints[1]
        dx = (right_eye.x - left_eye.x)
        dy = (right_eye.y - left_eye.y)
        if abs(dx) < 1e-5:
            return 0.0
        angle = np.degrees(np.arctan2(dy, dx))
        return angle

    def _estimate_frontality(self, rel_box, location_data) -> Optional[float]:
        if location_data is None or not location_data.relative_keypoints:
            return None
        keypoints = location_data.relative_keypoints
        if len(keypoints) < 3:
            return None
        nose = keypoints[2]
        center_x = rel_box.xmin + (rel_box.width * 0.5)
        if rel_box.width <= 1e-5:
            return None
        offset = (nose.x - center_x) / rel_box.width
        return max(0.0, 1.0 - min(1.0, abs(offset) / 0.22))

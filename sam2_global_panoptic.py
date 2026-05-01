#!/usr/bin/env python3
"""Dense global panoptic segmentation with SAM2-first or OneFormer-first masks."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor
from transformers import CLIPModel, CLIPProcessor
from transformers import OneFormerForUniversalSegmentation, OneFormerProcessor


@dataclass
class CoarseSegment:
    source_id: int
    id: int
    label_id: int
    label: str
    score: float
    area: int


@dataclass
class RefinedMask:
    id: int
    mask: np.ndarray
    sam_score: float
    iou_with_coarse: float
    priority: float


@dataclass
class PanopticSegment:
    id: int
    label: str
    semantic_tag: str
    tag_candidates: list[str]
    open_world_tags: list[str]
    label_source: str
    tag_source: str
    open_world_tag_source: str | None
    fallback_tag: str
    tag_box_xyxy: list[float] | None
    tag_match_score: float | None
    area: int
    bbox_xywh: list[int]
    score: float
    mask_path: str
    refined_by_sam2: bool
    sam_score: float | None
    sam_iou_with_coarse: float | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a dense panoptic id map with SAM2 AMG or OneFormer, "
            "using OneFormer as the global coverage and label fallback."
        )
    )
    parser.add_argument("--image", required=True, type=Path, help="Input image path.")
    parser.add_argument("--output", default=Path("outputs/global"), type=Path)
    parser.add_argument(
        "--coarse-source",
        choices=("florence2-guided-sam2", "sam2-amg-merge", "sam2-amg", "oneformer"),
        default="sam2-amg",
        help="sam2-amg-merge uses SAM2 masks then CLIP-neighbor merging; florence2-guided-sam2 uses Florence boxes + OneFormer points to prompt SAM2; sam2-amg uses SAM2 automatic masks; oneformer is the dense closed-set baseline.",
    )
    parser.add_argument(
        "--coarse-model",
        default="shi-labs/oneformer_ade20k_swin_large",
        help="Hugging Face OneFormer model id.",
    )
    parser.add_argument(
        "--sam2-model",
        default="facebook/sam2.1-hiera-large",
        help="SAM2 Hugging Face model id.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--coarse-threshold", default=0.5, type=float)
    parser.add_argument("--coarse-mask-threshold", default=0.5, type=float)
    parser.add_argument("--coarse-overlap-threshold", default=0.8, type=float)
    parser.add_argument("--amg-points-per-side", default=32, type=int)
    parser.add_argument("--amg-points-per-batch", default=64, type=int)
    parser.add_argument("--amg-pred-iou-thresh", default=0.8, type=float)
    parser.add_argument("--amg-stability-score-thresh", default=0.95, type=float)
    parser.add_argument("--amg-min-mask-region-area", default=100, type=int)
    parser.add_argument("--amg-min-area", default=100, type=int)
    parser.add_argument(
        "--amg-max-masks",
        default=0,
        type=int,
        help="0 means use all SAM2 AMG masks.",
    )
    parser.add_argument(
        "--amg-min-unassigned-ratio",
        default=0.15,
        type=float,
        help="Only claim a SAM2 mask if at least this fraction is not already claimed.",
    )
    parser.add_argument("--merge-clip-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--merge-min-area", default=800, type=int)
    parser.add_argument("--merge-force-min-area", default=100, type=int)
    parser.add_argument("--merge-score-thresh", default=0.62, type=float)
    parser.add_argument("--merge-clip-thresh", default=0.72, type=float)
    parser.add_argument("--merge-containment-thresh", default=0.85, type=float)
    parser.add_argument("--merge-containment-area-ratio", default=0.35, type=float)
    parser.add_argument("--merge-max-rounds", default=3, type=int)
    parser.add_argument("--min-refine-area", default=1024, type=int)
    parser.add_argument(
        "--max-refine-segments",
        default=0,
        type=int,
        help="0 means refine all eligible segments.",
    )
    parser.add_argument("--max-positive-points", default=8, type=int)
    parser.add_argument("--max-negative-points", default=8, type=int)
    parser.add_argument("--sam-min-score", default=0.0, type=float)
    parser.add_argument("--sam-min-iou", default=0.2, type=float)
    parser.add_argument(
        "--refine-boundary-dilation",
        default=32,
        type=int,
        help="Limit SAM2 refined masks to the coarse mask plus this many pixels.",
    )
    parser.add_argument("--disable-sam-refine", action="store_true")
    parser.add_argument(
        "--tagger",
        choices=("florence2", "ram-plus", "oneformer"),
        default="florence2",
        help="florence2 matches dense region captions to masks; ram-plus adds open-world tag candidates; oneformer only uses dense fallback labels.",
    )
    parser.add_argument(
        "--tagger-apply",
        choices=("candidates-only", "replace-semantic-tag"),
        default="candidates-only",
        help="Keep stable OneFormer semantic_tag by default; optionally replace it with RAM++ top tag.",
    )
    parser.add_argument(
        "--florence2-model",
        default="microsoft/Florence-2-large",
        help="Florence-2 model id for dense region caption tagging.",
    )
    parser.add_argument(
        "--florence2-task",
        default="<DENSE_REGION_CAPTION>",
        choices=("<DENSE_REGION_CAPTION>", "<OD>"),
    )
    parser.add_argument("--florence2-max-new-tokens", default=1024, type=int)
    parser.add_argument("--florence2-num-beams", default=3, type=int)
    parser.add_argument("--florence2-min-mask-in-box", default=0.15, type=float)
    parser.add_argument("--florence2-min-box-in-mask", default=0.05, type=float)
    parser.add_argument("--florence2-min-match-score", default=0.08, type=float)
    parser.add_argument("--guided-min-region-area", default=256, type=int)
    parser.add_argument("--guided-max-detections", default=0, type=int)
    parser.add_argument("--guided-min-sam-score", default=0.0, type=float)
    parser.add_argument("--guided-min-coarse-iou", default=0.05, type=float)
    parser.add_argument(
        "--ram-plus-checkpoint",
        default=None,
        type=Path,
        help="Path to ram_plus_swin_large_14m.pth. If omitted, download from Hugging Face.",
    )
    parser.add_argument(
        "--ram-plus-repo",
        default="xinyu1205/recognize-anything-plus-model",
        help="Hugging Face repo for RAM++ checkpoint auto-download.",
    )
    parser.add_argument(
        "--ram-plus-filename",
        default="ram_plus_swin_large_14m.pth",
        help="RAM++ checkpoint filename inside the Hugging Face repo.",
    )
    parser.add_argument("--ram-plus-image-size", default=384, type=int)
    parser.add_argument("--ram-plus-max-tags", default=5, type=int)
    parser.add_argument(
        "--tagger-min-area",
        default=512,
        type=int,
        help="Use OneFormer fallback tags for smaller regions.",
    )
    parser.add_argument("--overlay-alpha", default=0.45, type=float)
    parser.add_argument(
        "--min-label-area",
        default=800,
        type=int,
        help="Do not draw text labels for regions smaller than this area.",
    )
    return parser.parse_args()


def load_rgb_image(path: Path) -> tuple[Image.Image, np.ndarray]:
    pil_image = Image.open(path).convert("RGB")
    return pil_image, np.asarray(pil_image)


def masked_crop(
    image: np.ndarray,
    mask: np.ndarray,
    bbox_xywh: list[int],
    background: int = 127,
) -> Image.Image:
    x, y, w, h = bbox_xywh
    crop = image[y : y + h, x : x + w].copy()
    crop_mask = mask[y : y + h, x : x + w].astype(bool)
    bg = np.full_like(crop, np.clip(background, 0, 255), dtype=np.uint8)
    crop = np.where(crop_mask[..., None], crop, bg)
    return Image.fromarray(crop)


def sanitize_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", name.strip().lower())
    return cleaned.strip("_") or "segment"


def bbox_xywh_from_mask(mask: np.ndarray) -> list[int]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return [0, 0, 0, 0]
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return [x0, y0, x1 - x0, y1 - y0]


def xywh_to_xyxy(bbox_xywh: list[int]) -> tuple[int, int, int, int]:
    x, y, w, h = bbox_xywh
    return x, y, x + w, y + h


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def fill_void_pixels(id_map: np.ndarray) -> np.ndarray:
    """Fill zero pixels by repeatedly copying 4-neighbor ids."""
    filled = id_map.copy()
    if np.all(filled > 0):
        return filled
    if not np.any(filled > 0):
        filled[:, :] = 1
        return filled

    height, width = filled.shape
    for _ in range(height + width):
        void = filled == 0
        if not np.any(void):
            break

        updates = np.zeros_like(filled)
        updates[1:, :] = np.where(void[1:, :] & (filled[:-1, :] > 0), filled[:-1, :], updates[1:, :])
        updates[:-1, :] = np.where(
            void[:-1, :] & (filled[1:, :] > 0) & (updates[:-1, :] == 0),
            filled[1:, :],
            updates[:-1, :],
        )
        updates[:, 1:] = np.where(
            void[:, 1:] & (filled[:, :-1] > 0) & (updates[:, 1:] == 0),
            filled[:, :-1],
            updates[:, 1:],
        )
        updates[:, :-1] = np.where(
            void[:, :-1] & (filled[:, 1:] > 0) & (updates[:, :-1] == 0),
            filled[:, 1:],
            updates[:, :-1],
        )
        if not np.any(updates > 0):
            break
        filled[updates > 0] = updates[updates > 0]

    if np.any(filled == 0):
        values, counts = np.unique(filled[filled > 0], return_counts=True)
        filled[filled == 0] = int(values[np.argmax(counts)])
    return filled


def run_oneformer(
    image: Image.Image,
    size_hw: tuple[int, int],
    model_id: str,
    device: torch.device,
    threshold: float,
    mask_threshold: float,
    overlap_threshold: float,
) -> tuple[np.ndarray, dict[int, CoarseSegment], str]:
    processor = OneFormerProcessor.from_pretrained(model_id)
    model = OneFormerForUniversalSegmentation.from_pretrained(model_id).to(device).eval()

    inputs = processor(images=image, task_inputs=["panoptic"], return_tensors="pt").to(device)
    with torch.inference_mode(), torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        outputs = model(**inputs)

    result = processor.post_process_panoptic_segmentation(
        outputs,
        threshold=threshold,
        mask_threshold=mask_threshold,
        overlap_mask_area_threshold=overlap_threshold,
        target_sizes=[size_hw],
    )[0]

    raw_map = result["segmentation"].detach().cpu().numpy().astype(np.int64)
    segments_info = result.get("segments_info", [])
    id2label = getattr(model.config, "id2label", {}) or {}
    label_source = f"oneformer:{model_id}"

    source_to_new: dict[int, int] = {}
    coarse_segments: dict[int, CoarseSegment] = {}
    for new_id, info in enumerate(segments_info, start=1):
        source_id = int(info["id"])
        label_id = int(info.get("label_id", -1))
        label = str(id2label.get(label_id, f"class_{label_id}"))
        score = float(info.get("score", 1.0))
        source_to_new[source_id] = new_id
        coarse_segments[new_id] = CoarseSegment(
            source_id=source_id,
            id=new_id,
            label_id=label_id,
            label=label,
            score=score,
            area=0,
        )

    dense_map = np.zeros(raw_map.shape, dtype=np.int32)
    for source_id, new_id in source_to_new.items():
        dense_map[raw_map == source_id] = new_id

    dense_map = fill_void_pixels(dense_map)
    for seg_id in np.unique(dense_map):
        seg_id_int = int(seg_id)
        area = int((dense_map == seg_id_int).sum())
        if seg_id_int not in coarse_segments:
            coarse_segments[seg_id_int] = CoarseSegment(
                source_id=seg_id_int,
                id=seg_id_int,
                label_id=-1,
                label="unknown",
                score=0.0,
                area=area,
            )
        else:
            coarse_segments[seg_id_int].area = area

    return dense_map, coarse_segments, label_source


def sample_positive_points(mask: np.ndarray, max_points: int) -> np.ndarray:
    if max_points <= 0:
        return np.zeros((0, 2), dtype=np.float32)

    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    if dist.max() <= 0:
        return np.zeros((0, 2), dtype=np.float32)

    coords = np.column_stack(np.where(dist > 0))
    values = dist[coords[:, 0], coords[:, 1]]
    order = np.argsort(values)[::-1]
    min_spacing = max(4.0, float(np.sqrt(mask.sum()) * 0.08))
    selected: list[tuple[float, float]] = []
    for idx in order:
        y, x = coords[idx]
        xy = np.array([float(x), float(y)])
        if all(np.linalg.norm(xy - np.array(prev)) >= min_spacing for prev in selected):
            selected.append((float(x), float(y)))
        if len(selected) >= max_points:
            break
    return np.asarray(selected, dtype=np.float32)


def sample_negative_points(mask: np.ndarray, max_points: int) -> np.ndarray:
    if max_points <= 0:
        return np.zeros((0, 2), dtype=np.float32)

    kernel = np.ones((31, 31), dtype=np.uint8)
    border = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool) & ~mask
    coords = np.column_stack(np.where(border))
    if len(coords) == 0:
        coords = np.column_stack(np.where(~mask))
    if len(coords) == 0:
        return np.zeros((0, 2), dtype=np.float32)

    pick_indices = np.linspace(0, len(coords) - 1, num=min(max_points, len(coords)), dtype=int)
    picked = coords[pick_indices]
    return np.asarray([(float(x), float(y)) for y, x in picked], dtype=np.float32)


def mask_to_xyxy(mask: np.ndarray) -> np.ndarray:
    x, y, w, h = bbox_xywh_from_mask(mask)
    return np.asarray([x, y, x + w, y + h], dtype=np.float32)


def build_sam2_predictor(model_id: str, device: str):
    try:
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency `sam2`. Install with:\n"
            "  pip install git+https://github.com/facebookresearch/sam2.git\n"
            "Or run with --disable-sam-refine for the OneFormer-only baseline."
        ) from exc

    try:
        return SAM2ImagePredictor.from_pretrained(model_id, device=device)
    except TypeError:
        predictor = SAM2ImagePredictor.from_pretrained(model_id)
        if hasattr(predictor, "model"):
            predictor.model.to(device)
        return predictor


def build_sam2_amg(args: argparse.Namespace):
    try:
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency `sam2`. Install with:\n"
            "  pip install git+https://github.com/facebookresearch/sam2.git\n"
            "Or run with --coarse-source oneformer --disable-sam-refine."
        ) from exc

    return SAM2AutomaticMaskGenerator.from_pretrained(
        args.sam2_model,
        device=args.device,
        points_per_side=args.amg_points_per_side,
        points_per_batch=args.amg_points_per_batch,
        pred_iou_thresh=args.amg_pred_iou_thresh,
        stability_score_thresh=args.amg_stability_score_thresh,
        min_mask_region_area=args.amg_min_mask_region_area,
        output_mode="binary_mask",
    )


def majority_label_from_fallback(
    mask: np.ndarray,
    fallback_map: np.ndarray,
    fallback_segments: dict[int, CoarseSegment],
) -> tuple[int, str, float, int]:
    ids, counts = np.unique(fallback_map[mask], return_counts=True)
    valid = ids > 0
    if not np.any(valid):
        return -1, "unknown", 0.0, -1
    ids = ids[valid]
    counts = counts[valid]
    winner = int(ids[int(np.argmax(counts))])
    fallback = fallback_segments.get(
        winner, CoarseSegment(winner, winner, -1, "unknown", 0.0, 0)
    )
    purity = float(counts.max() / max(1, counts.sum()))
    return fallback.label_id, fallback.label, purity, winner


def run_sam2_amg_primary(
    image: np.ndarray,
    fallback_map: np.ndarray,
    fallback_segments: dict[int, CoarseSegment],
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[int, CoarseSegment], str]:
    generator = build_sam2_amg(args)
    with torch.inference_mode(), torch.autocast(
        device_type=torch.device(args.device).type,
        dtype=torch.bfloat16,
        enabled=torch.device(args.device).type == "cuda",
    ):
        masks = generator.generate(image)

    masks = [m for m in masks if int(m.get("area", 0)) >= args.amg_min_area]
    masks.sort(
        key=lambda m: (
            float(m.get("predicted_iou", 0.0)) * float(m.get("stability_score", 0.0)),
            int(m.get("area", 0)),
        ),
        reverse=True,
    )
    if args.amg_max_masks > 0:
        masks = masks[: args.amg_max_masks]

    dense_map = np.zeros(fallback_map.shape, dtype=np.int32)
    coarse_segments: dict[int, CoarseSegment] = {}
    next_id = 1

    for mask_record in masks:
        mask = np.asarray(mask_record["segmentation"]).astype(bool)
        area = int(mask.sum())
        if area == 0:
            continue
        unassigned = mask & (dense_map == 0)
        unassigned_area = int(unassigned.sum())
        if unassigned_area / max(1, area) < args.amg_min_unassigned_ratio:
            continue

        label_id, label, purity, _fallback_id = majority_label_from_fallback(
            unassigned, fallback_map, fallback_segments
        )
        sam_quality = float(mask_record.get("predicted_iou", 0.0)) * float(
            mask_record.get("stability_score", 0.0)
        )
        dense_map[unassigned] = next_id
        coarse_segments[next_id] = CoarseSegment(
            source_id=next_id,
            id=next_id,
            label_id=label_id,
            label=label,
            score=float(sam_quality * max(purity, 0.05)),
            area=unassigned_area,
        )
        next_id += 1

    for fallback_id in sorted(int(v) for v in np.unique(fallback_map) if int(v) > 0):
        remaining = (dense_map == 0) & (fallback_map == fallback_id)
        area = int(remaining.sum())
        if area == 0:
            continue
        fallback = fallback_segments.get(
            fallback_id,
            CoarseSegment(fallback_id, fallback_id, -1, "unknown", 0.0, area),
        )
        dense_map[remaining] = next_id
        coarse_segments[next_id] = CoarseSegment(
            source_id=fallback_id,
            id=next_id,
            label_id=fallback.label_id,
            label=fallback.label,
            score=float(fallback.score),
            area=area,
        )
        next_id += 1

    dense_map = fill_void_pixels(dense_map)
    for seg_id in np.unique(dense_map):
        seg_id_int = int(seg_id)
        if seg_id_int <= 0:
            continue
        area = int((dense_map == seg_id_int).sum())
        if seg_id_int in coarse_segments:
            coarse_segments[seg_id_int].area = area

    return dense_map, coarse_segments, f"sam2-amg:{args.sam2_model}+oneformer-labels:{args.coarse_model}"


def segment_mean_lab(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    if not np.any(mask):
        return np.zeros(3, dtype=np.float32)
    return lab[mask].mean(axis=0)


def compute_clip_features_for_segments(
    image: np.ndarray,
    id_map: np.ndarray,
    segment_ids: list[int],
    args: argparse.Namespace,
) -> dict[int, torch.Tensor]:
    if not segment_ids:
        return {}
    device = torch.device(args.device)
    model = CLIPModel.from_pretrained(args.merge_clip_model).to(device).eval()
    processor = CLIPProcessor.from_pretrained(args.merge_clip_model)

    crops: list[Image.Image] = []
    valid_ids: list[int] = []
    for seg_id in segment_ids:
        mask = id_map == seg_id
        bbox = bbox_xywh_from_mask(mask)
        if bbox[2] <= 0 or bbox[3] <= 0:
            continue
        crops.append(masked_crop(image, mask, bbox))
        valid_ids.append(seg_id)

    features: dict[int, torch.Tensor] = {}
    for start in range(0, len(crops), 32):
        batch = crops[start : start + 32]
        batch_ids = valid_ids[start : start + 32]
        inputs = processor(images=batch, return_tensors="pt").to(device)
        with torch.inference_mode():
            image_features = model.get_image_features(**inputs)
        image_features = F.normalize(image_features, dim=-1).detach().cpu()
        for seg_id, feature in zip(batch_ids, image_features):
            features[seg_id] = feature

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return features


def neighbor_ids_for_segment(id_map: np.ndarray, seg_id: int) -> dict[int, int]:
    mask = id_map == seg_id
    if not np.any(mask):
        return {}
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1).astype(bool) & ~mask
    ids, counts = np.unique(id_map[ring], return_counts=True)
    return {int(i): int(c) for i, c in zip(ids, counts) if int(i) > 0 and int(i) != seg_id}


def update_segment_areas(
    id_map: np.ndarray,
    coarse_segments: dict[int, CoarseSegment],
) -> dict[int, CoarseSegment]:
    present = {int(v) for v in np.unique(id_map) if int(v) > 0}
    updated: dict[int, CoarseSegment] = {}
    for seg_id in present:
        segment = coarse_segments.get(
            seg_id,
            CoarseSegment(seg_id, seg_id, -1, "unknown", 0.0, 0),
        )
        segment.area = int((id_map == seg_id).sum())
        updated[seg_id] = segment
    return updated


class UnionFind:
    def __init__(self, items: list[int]) -> None:
        self.parent = {item: item for item in items}

    def find(self, item: int) -> int:
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, a: int, b: int) -> None:
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a == root_b:
            return
        self.parent[root_a] = root_b


def merge_edge_score(
    seg_id: int,
    neighbor_id: int,
    contact: int,
    contact_total: int,
    features: dict[int, torch.Tensor],
    colors: dict[int, np.ndarray],
) -> tuple[float, float]:
    clip_sim = float(torch.dot(features[seg_id], features[neighbor_id]).item())
    color_dist = float(np.linalg.norm(colors[seg_id] - colors[neighbor_id]))
    color_sim = max(0.0, 1.0 - color_dist / 80.0)
    contact_score = contact / max(1, contact_total)
    score = 0.60 * clip_sim + 0.25 * color_sim + 0.15 * contact_score
    return score, clip_sim


def graph_merge_small_masks(
    id_map: np.ndarray,
    coarse_segments: dict[int, CoarseSegment],
    features: dict[int, torch.Tensor],
    colors: dict[int, np.ndarray],
    args: argparse.Namespace,
) -> np.ndarray:
    segment_ids = sorted(int(v) for v in np.unique(id_map) if int(v) > 0)
    uf = UnionFind(segment_ids)

    for seg_id in segment_ids:
        if seg_id not in coarse_segments or seg_id not in features:
            continue
        area = coarse_segments[seg_id].area
        if area >= args.merge_min_area:
            continue
        neighbors = neighbor_ids_for_segment(id_map, seg_id)
        if not neighbors:
            continue
        contact_total = sum(neighbors.values())
        best_neighbor = -1
        best_score = -1.0
        force_merge = area < args.merge_force_min_area
        for neighbor_id, contact in neighbors.items():
            if neighbor_id not in coarse_segments or neighbor_id not in features:
                continue
            score, clip_sim = merge_edge_score(
                seg_id, neighbor_id, contact, contact_total, features, colors
            )
            if clip_sim < args.merge_clip_thresh and not force_merge:
                continue
            if score > best_score:
                best_score = score
                best_neighbor = neighbor_id
        if best_neighbor > 0 and (best_score >= args.merge_score_thresh or force_merge):
            uf.union(seg_id, best_neighbor)

    remap: dict[int, int] = {}
    for seg_id in segment_ids:
        root = uf.find(seg_id)
        component = [sid for sid in segment_ids if uf.find(sid) == root]
        if len(component) == 1:
            remap[seg_id] = seg_id
            continue
        target = max(component, key=lambda sid: coarse_segments.get(sid, CoarseSegment(sid, sid, -1, "", 0.0, 0)).area)
        for sid in component:
            remap[sid] = target

    merged = id_map.copy()
    for src, dst in remap.items():
        if src != dst:
            merged[id_map == src] = dst
    return merged


def containment_merge_small_masks(
    id_map: np.ndarray,
    coarse_segments: dict[int, CoarseSegment],
    features: dict[int, torch.Tensor],
    args: argparse.Namespace,
) -> np.ndarray:
    segment_ids = sorted(int(v) for v in np.unique(id_map) if int(v) > 0)
    merged = id_map.copy()
    kernel = np.ones((9, 9), dtype=np.uint8)

    for seg_id in segment_ids:
        if seg_id not in coarse_segments or seg_id not in features:
            continue
        area = coarse_segments[seg_id].area
        if area >= args.merge_min_area:
            continue
        mask = merged == seg_id
        if not np.any(mask):
            continue
        search = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)
        ids, counts = np.unique(merged[search & ~mask], return_counts=True)
        best_target = -1
        best_containment = 0.0
        for target_id, contact in zip(ids, counts):
            target_id = int(target_id)
            if target_id <= 0 or target_id == seg_id or target_id not in coarse_segments:
                continue
            target_area = coarse_segments[target_id].area
            if target_area <= area:
                continue
            area_ratio = area / max(1, target_area)
            if area_ratio > args.merge_containment_area_ratio:
                continue
            target_dilated = cv2.dilate(
                (merged == target_id).astype(np.uint8), kernel, iterations=1
            ).astype(bool)
            containment = float(np.logical_and(mask, target_dilated).sum() / max(1, area))
            if containment > best_containment:
                best_containment = containment
                best_target = target_id
        if best_target <= 0 or best_containment < args.merge_containment_thresh:
            continue
        clip_sim = float(torch.dot(features[seg_id], features[best_target]).item())
        if clip_sim >= args.merge_clip_thresh or area < args.merge_force_min_area:
            merged[mask] = best_target
    return merged


def merge_small_masks_with_clip(
    image: np.ndarray,
    id_map: np.ndarray,
    coarse_segments: dict[int, CoarseSegment],
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[int, CoarseSegment]]:
    merged_map = id_map.copy()
    coarse_segments = update_segment_areas(merged_map, coarse_segments)

    for _round in range(max(1, args.merge_max_rounds)):
        segment_ids = sorted(int(v) for v in np.unique(merged_map) if int(v) > 0)
        small_ids = [
            seg_id
            for seg_id in segment_ids
            if coarse_segments.get(seg_id, CoarseSegment(seg_id, seg_id, -1, "", 0.0, 0)).area
            < args.merge_min_area
        ]
        if not small_ids:
            break

        features = compute_clip_features_for_segments(image, merged_map, segment_ids, args)
        colors = {seg_id: segment_mean_lab(image, merged_map == seg_id) for seg_id in segment_ids}
        before = merged_map.copy()
        merged_map = containment_merge_small_masks(
            merged_map, coarse_segments, features, args
        )
        coarse_segments = update_segment_areas(merged_map, coarse_segments)
        merged_map = graph_merge_small_masks(
            merged_map, coarse_segments, features, colors, args
        )
        coarse_segments = update_segment_areas(merged_map, coarse_segments)
        changed = not np.array_equal(before, merged_map)
        if not changed:
            break

    return fill_void_pixels(merged_map), coarse_segments


def run_sam2_amg_merge(
    image: np.ndarray,
    fallback_map: np.ndarray,
    fallback_segments: dict[int, CoarseSegment],
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[int, CoarseSegment], str]:
    id_map, coarse_segments, _label_source = run_sam2_amg_primary(
        image=image,
        fallback_map=fallback_map,
        fallback_segments=fallback_segments,
        args=args,
    )
    merged_map, merged_segments = merge_small_masks_with_clip(
        image=image,
        id_map=id_map,
        coarse_segments=coarse_segments,
        args=args,
    )
    return (
        merged_map,
        merged_segments,
        f"sam2-amg-merge:{args.sam2_model}+clip:{args.merge_clip_model}+oneformer-labels:{args.coarse_model}",
    )


def best_fallback_region_for_box(
    box_xyxy: list[float],
    fallback_map: np.ndarray,
    fallback_segments: dict[int, CoarseSegment],
    min_area: int,
) -> tuple[int, np.ndarray, float] | None:
    x0, y0, x1, y1 = [int(round(v)) for v in box_xyxy]
    height, width = fallback_map.shape
    x0 = max(0, min(width, x0))
    x1 = max(0, min(width, x1))
    y0 = max(0, min(height, y0))
    y1 = max(0, min(height, y1))
    if x1 <= x0 or y1 <= y0:
        return None

    box_mask = np.zeros(fallback_map.shape, dtype=bool)
    box_mask[y0:y1, x0:x1] = True
    ids, counts = np.unique(fallback_map[box_mask], return_counts=True)
    best_id = -1
    best_score = 0.0
    best_mask: np.ndarray | None = None
    box_area = max(1, int(box_mask.sum()))
    for seg_id, inter in zip(ids, counts):
        seg_id_int = int(seg_id)
        if seg_id_int <= 0:
            continue
        coarse = fallback_segments.get(seg_id_int)
        seg_area = coarse.area if coarse else int((fallback_map == seg_id_int).sum())
        if seg_area < min_area:
            continue
        region = fallback_map == seg_id_int
        region_in_box = region & box_mask
        if not np.any(region_in_box):
            continue
        score = float((int(inter) / box_area) * (int(inter) / max(1, seg_area)) ** 0.5)
        if score > best_score:
            best_id = seg_id_int
            best_score = score
            best_mask = region_in_box

    if best_mask is None:
        return None
    return best_id, best_mask, best_score


def sample_negative_points_for_box(
    target_mask: np.ndarray,
    box_xyxy: list[float],
    max_points: int,
) -> np.ndarray:
    if max_points <= 0:
        return np.zeros((0, 2), dtype=np.float32)
    x0, y0, x1, y1 = [int(round(v)) for v in box_xyxy]
    height, width = target_mask.shape
    x0 = max(0, min(width, x0))
    x1 = max(0, min(width, x1))
    y0 = max(0, min(height, y0))
    y1 = max(0, min(height, y1))
    if x1 <= x0 or y1 <= y0:
        return sample_negative_points(target_mask, max_points)

    box_mask = np.zeros(target_mask.shape, dtype=bool)
    box_mask[y0:y1, x0:x1] = True
    negative = box_mask & ~target_mask
    coords = np.column_stack(np.where(negative))
    if len(coords) == 0:
        return sample_negative_points(target_mask, max_points)
    pick_indices = np.linspace(0, len(coords) - 1, num=min(max_points, len(coords)), dtype=int)
    picked = coords[pick_indices]
    return np.asarray([(float(x), float(y)) for y, x in picked], dtype=np.float32)


def run_florence2_guided_sam2(
    image_pil: Image.Image,
    image: np.ndarray,
    fallback_map: np.ndarray,
    fallback_segments: dict[int, CoarseSegment],
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[int, CoarseSegment], str]:
    florence = Florence2Tagger(args)
    detections = florence.detect(image_pil)
    if args.guided_max_detections > 0:
        detections = detections[: args.guided_max_detections]

    predictor = build_sam2_predictor(args.sam2_model, args.device)
    predictor.set_image(image)

    candidates: list[tuple[float, np.ndarray, CoarseSegment, float, float, list[float]]] = []
    for detection in detections:
        region = best_fallback_region_for_box(
            detection.box_xyxy,
            fallback_map,
            fallback_segments,
            args.guided_min_region_area,
        )
        if region is None:
            continue
        fallback_id, target_mask, coarse_score = region
        pos_points = sample_positive_points(target_mask, args.max_positive_points)
        if len(pos_points) == 0:
            continue
        neg_points = sample_negative_points_for_box(
            target_mask,
            detection.box_xyxy,
            args.max_negative_points,
        )
        point_coords = np.concatenate([pos_points, neg_points], axis=0)
        point_labels = np.concatenate(
            [
                np.ones(len(pos_points), dtype=np.int32),
                np.zeros(len(neg_points), dtype=np.int32),
            ]
        )
        box = np.asarray(detection.box_xyxy, dtype=np.float32)

        with torch.inference_mode(), torch.autocast(
            device_type=torch.device(args.device).type,
            dtype=torch.bfloat16,
            enabled=torch.device(args.device).type == "cuda",
        ):
            masks, scores, _logits = predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                box=box,
                multimask_output=True,
            )

        best: tuple[float, float, float, np.ndarray] | None = None
        for mask_candidate, score in zip(masks, scores):
            candidate = np.asarray(mask_candidate).astype(bool)
            coarse_iou = mask_iou(candidate, target_mask)
            sam_score = float(score)
            if sam_score < args.guided_min_sam_score or coarse_iou < args.guided_min_coarse_iou:
                continue
            rank = sam_score * max(coarse_iou, 0.05) * max(coarse_score, 0.05)
            if best is None or rank > best[0]:
                best = (rank, sam_score, coarse_iou, candidate)
        if best is None:
            continue

        rank, sam_score, coarse_iou, best_mask = best
        fallback = fallback_segments.get(
            fallback_id,
            CoarseSegment(fallback_id, fallback_id, -1, "unknown", 0.0, 0),
        )
        segment = CoarseSegment(
            source_id=fallback_id,
            id=0,
            label_id=fallback.label_id,
            label=detection.label,
            score=float(rank),
            area=int(best_mask.sum()),
        )
        candidates.append(
            (rank, best_mask, segment, sam_score, coarse_iou, detection.box_xyxy)
        )

    candidates.sort(key=lambda item: item[0], reverse=True)
    dense_map = np.zeros(fallback_map.shape, dtype=np.int32)
    coarse_segments: dict[int, CoarseSegment] = {}
    next_id = 1
    for _rank, mask, segment, _sam_score, _coarse_iou, _box in candidates:
        unassigned = mask & (dense_map == 0)
        area = int(unassigned.sum())
        if area < args.guided_min_region_area:
            continue
        dense_map[unassigned] = next_id
        segment.id = next_id
        segment.area = area
        coarse_segments[next_id] = segment
        next_id += 1

    for fallback_id in sorted(int(v) for v in np.unique(fallback_map) if int(v) > 0):
        remaining = (dense_map == 0) & (fallback_map == fallback_id)
        area = int(remaining.sum())
        if area == 0:
            continue
        fallback = fallback_segments.get(
            fallback_id,
            CoarseSegment(fallback_id, fallback_id, -1, "unknown", 0.0, area),
        )
        dense_map[remaining] = next_id
        coarse_segments[next_id] = CoarseSegment(
            source_id=fallback_id,
            id=next_id,
            label_id=fallback.label_id,
            label=fallback.label,
            score=fallback.score,
            area=area,
        )
        next_id += 1

    return (
        fill_void_pixels(dense_map),
        coarse_segments,
        f"florence2-guided-sam2:{args.florence2_model}+sam2:{args.sam2_model}+oneformer-fallback:{args.coarse_model}",
    )


def refine_segments_with_sam2(
    image: np.ndarray,
    coarse_map: np.ndarray,
    coarse_segments: dict[int, CoarseSegment],
    args: argparse.Namespace,
) -> dict[int, RefinedMask]:
    predictor = build_sam2_predictor(args.sam2_model, args.device)
    predictor.set_image(image)

    eligible = [
        seg
        for seg in coarse_segments.values()
        if seg.area >= args.min_refine_area and np.any(coarse_map == seg.id)
    ]
    eligible.sort(key=lambda seg: seg.area, reverse=True)
    if args.max_refine_segments > 0:
        eligible = eligible[: args.max_refine_segments]

    refined: dict[int, RefinedMask] = {}
    for seg in eligible:
        coarse_mask = coarse_map == seg.id
        pos_points = sample_positive_points(coarse_mask, args.max_positive_points)
        neg_points = sample_negative_points(coarse_mask, args.max_negative_points)
        if len(pos_points) == 0:
            continue

        point_coords = np.concatenate([pos_points, neg_points], axis=0)
        point_labels = np.concatenate(
            [
                np.ones(len(pos_points), dtype=np.int32),
                np.zeros(len(neg_points), dtype=np.int32),
            ]
        )
        box = mask_to_xyxy(coarse_mask)

        with torch.inference_mode(), torch.autocast(
            device_type=torch.device(args.device).type,
            dtype=torch.bfloat16,
            enabled=torch.device(args.device).type == "cuda",
        ):
            masks, scores, _logits = predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                box=box,
                multimask_output=True,
            )

        best: tuple[float, float, np.ndarray] | None = None
        for mask_candidate, score in zip(masks, scores):
            candidate = np.asarray(mask_candidate).astype(bool)
            iou = mask_iou(candidate, coarse_mask)
            sam_score = float(score)
            if sam_score < args.sam_min_score or iou < args.sam_min_iou:
                continue
            rank = iou * max(sam_score, 0.0)
            if best is None or rank > best[0]:
                best = (rank, sam_score, candidate)

        if best is None:
            continue

        _rank, sam_score, best_mask = best
        iou = mask_iou(best_mask, coarse_mask)
        refined[seg.id] = RefinedMask(
            id=seg.id,
            mask=best_mask,
            sam_score=sam_score,
            iou_with_coarse=iou,
            priority=max(sam_score, 0.0) * max(seg.score, 0.0),
        )

    return refined


def compose_dense_map(
    coarse_map: np.ndarray,
    coarse_segments: dict[int, CoarseSegment],
    refined: dict[int, RefinedMask],
    boundary_dilation: int,
) -> np.ndarray:
    claim_id = np.zeros_like(coarse_map, dtype=np.int32)
    claim_priority = np.zeros(coarse_map.shape, dtype=np.float32)

    kernel_size = max(1, boundary_dilation * 2 + 1)
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    for seg_id, refined_mask in refined.items():
        original = coarse_map == seg_id
        if boundary_dilation > 0:
            allowed = cv2.dilate(original.astype(np.uint8), kernel, iterations=1).astype(bool)
            candidate = refined_mask.mask & allowed
        else:
            candidate = refined_mask.mask
        update = candidate & (refined_mask.priority >= claim_priority)
        claim_id[update] = seg_id
        claim_priority[update] = refined_mask.priority

    final_map = claim_id.copy()
    unclaimed = final_map == 0
    final_map[unclaimed] = coarse_map[unclaimed]
    final_map = fill_void_pixels(final_map)

    valid_ids = set(coarse_segments.keys())
    invalid = ~np.isin(final_map, list(valid_ids))
    if np.any(invalid):
        final_map[invalid] = coarse_map[invalid]
    return fill_void_pixels(final_map)


def save_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255)).save(path)


def save_panoptic_id(id_map: np.ndarray, path: Path) -> None:
    if int(id_map.max()) > np.iinfo(np.uint16).max:
        raise ValueError("Too many segment ids for uint16 PNG output.")
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(id_map.astype(np.uint16)).save(path)


def save_overlay(image: np.ndarray, id_map: np.ndarray, path: Path, alpha: float) -> None:
    rng = np.random.default_rng(11)
    overlay = image.copy().astype(np.float32)
    for seg_id in sorted(int(v) for v in np.unique(id_map) if int(v) > 0):
        color = rng.integers(32, 256, size=3).astype(np.float32)
        mask = id_map == seg_id
        overlay[mask] = overlay[mask] * (1.0 - alpha) + color * alpha
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)).save(path)


def label_anchor(mask: np.ndarray) -> tuple[int, int]:
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    if dist.max() <= 0:
        ys, xs = np.where(mask)
        return int(xs.mean()), int(ys.mean())
    y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return int(x), int(y)


def draw_text_label(canvas: np.ndarray, text: str, anchor: tuple[int, int]) -> None:
    x, y = anchor
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.48
    thickness = 1
    text = text.split(",")[0].strip() or text
    if len(text) > 24:
        text = text[:21] + "..."
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = 4
    h, w = canvas.shape[:2]
    x0 = int(np.clip(x - tw // 2 - pad, 0, max(0, w - tw - 2 * pad - 1)))
    y0 = int(np.clip(y - th // 2 - pad, 0, max(0, h - th - baseline - 2 * pad - 1)))
    x1 = x0 + tw + 2 * pad
    y1 = y0 + th + baseline + 2 * pad
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 0, 0), thickness=-1)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (255, 255, 255), thickness=1)
    cv2.putText(
        canvas,
        text,
        (x0 + pad, y0 + pad + th),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def save_tagged_overlay(
    image: np.ndarray,
    id_map: np.ndarray,
    segments: list[PanopticSegment],
    path: Path,
    alpha: float,
    min_label_area: int,
) -> None:
    rng = np.random.default_rng(11)
    overlay = image.copy().astype(np.float32)
    segment_by_id = {segment.id: segment for segment in segments}
    for seg_id in sorted(int(v) for v in np.unique(id_map) if int(v) > 0):
        color = rng.integers(32, 256, size=3).astype(np.float32)
        mask = id_map == seg_id
        overlay[mask] = overlay[mask] * (1.0 - alpha) + color * alpha

    canvas = np.clip(overlay, 0, 255).astype(np.uint8)
    boundaries = np.zeros(id_map.shape, dtype=np.uint8)
    for seg_id in sorted(int(v) for v in np.unique(id_map) if int(v) > 0):
        mask = (id_map == seg_id).astype(np.uint8)
        boundary = mask - cv2.erode(mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
        boundaries[boundary > 0] = 255
        segment = segment_by_id.get(seg_id)
        if segment is None or segment.area < min_label_area:
            continue
        draw_text_label(canvas, segment.semantic_tag, label_anchor(mask.astype(bool)))

    canvas[boundaries > 0] = (255, 255, 255)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(path)


def parse_ram_tags(tag_text: str, max_tags: int) -> list[str]:
    tags = [tag.strip() for tag in tag_text.replace(",", "|").split("|")]
    tags = [tag for tag in tags if tag]
    deduped: list[str] = []
    seen: set[str] = set()
    for tag in tags:
        key = tag.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(tag)
        if len(deduped) >= max_tags:
            break
    return deduped


class RamPlusTagger:
    def __init__(self, args: argparse.Namespace) -> None:
        try:
            from huggingface_hub import hf_hub_download
            from ram import get_transform, inference_ram
            from ram.models import ram_plus
        except ImportError as exc:
            raise RuntimeError(
                "RAM++ dependencies are missing. Install requirements.txt or run with --tagger oneformer."
            ) from exc

        checkpoint = args.ram_plus_checkpoint
        if checkpoint is None:
            try:
                checkpoint = Path(
                    hf_hub_download(
                        repo_id=args.ram_plus_repo,
                        filename=args.ram_plus_filename,
                    )
                )
            except Exception as exc:
                raise RuntimeError(
                    "Failed to download RAM++ checkpoint. Provide --ram-plus-checkpoint "
                    "or run with --tagger oneformer."
                ) from exc

        self.device = torch.device(args.device)
        self.transform = get_transform(image_size=args.ram_plus_image_size)
        self.inference_ram = inference_ram
        self.max_tags = args.ram_plus_max_tags
        self.model = ram_plus(
            pretrained=str(checkpoint),
            image_size=args.ram_plus_image_size,
            vit="swin_l",
        ).eval().to(self.device)

    def predict(self, crop: Image.Image) -> list[str]:
        tensor = self.transform(crop).unsqueeze(0).to(self.device)
        tag_text, _tag_text_zh = self.inference_ram(tensor, self.model)
        return parse_ram_tags(str(tag_text), self.max_tags)


@dataclass
class FlorenceDetection:
    label: str
    box_xyxy: list[float]


class Florence2Tagger:
    def __init__(self, args: argparse.Namespace) -> None:
        self.device = torch.device(args.device)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(
            args.florence2_model,
            trust_remote_code=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            args.florence2_model,
            trust_remote_code=True,
            torch_dtype=dtype,
        ).eval().to(self.device)
        self.dtype = dtype
        self.task = args.florence2_task
        self.max_new_tokens = args.florence2_max_new_tokens
        self.num_beams = args.florence2_num_beams
        self.min_mask_in_box = args.florence2_min_mask_in_box
        self.min_box_in_mask = args.florence2_min_box_in_mask
        self.min_match_score = args.florence2_min_match_score

    def detect(self, image: Image.Image) -> list[FlorenceDetection]:
        inputs = self.processor(text=self.task, images=image, return_tensors="pt").to(
            self.device
        )
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype=self.dtype)
        with torch.inference_mode():
            generated_ids = self.model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=self.max_new_tokens,
                num_beams=self.num_beams,
                do_sample=False,
            )
        generated_text = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=False,
        )[0]
        parsed = self.processor.post_process_generation(
            generated_text,
            task=self.task,
            image_size=image.size,
        )
        result = parsed.get(self.task, {})
        bboxes = result.get("bboxes", [])
        labels = result.get("labels", [])
        detections: list[FlorenceDetection] = []
        for bbox, label in zip(bboxes, labels):
            if not label:
                continue
            detections.append(
                FlorenceDetection(
                    label=str(label).strip(),
                    box_xyxy=[float(v) for v in bbox],
                )
            )
        return detections


def box_mask_match(mask: np.ndarray, box_xyxy: list[float]) -> float:
    x0, y0, x1, y1 = [int(round(v)) for v in box_xyxy]
    height, width = mask.shape
    x0 = max(0, min(width, x0))
    x1 = max(0, min(width, x1))
    y0 = max(0, min(height, y0))
    y1 = max(0, min(height, y1))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    box_mask = np.zeros(mask.shape, dtype=bool)
    box_mask[y0:y1, x0:x1] = True
    inter = int(np.logical_and(mask, box_mask).sum())
    mask_area = int(mask.sum())
    box_area = int(box_mask.sum())
    if mask_area == 0 or box_area == 0:
        return 0.0
    mask_in_box = inter / mask_area
    box_in_mask = inter / box_area
    return float(np.sqrt(mask_in_box * box_in_mask))


def apply_florence2_tags(
    image_pil: Image.Image,
    final_map: np.ndarray,
    segments: list[PanopticSegment],
    args: argparse.Namespace,
) -> None:
    try:
        tagger = Florence2Tagger(args)
        detections = tagger.detect(image_pil)
    except Exception as exc:
        print(f"WARNING: Florence-2 tagging failed: {type(exc).__name__}: {exc}")
        print("WARNING: Falling back to OneFormer semantic tags.")
        return

    for segment in segments:
        mask = final_map == segment.id
        best_detection: FlorenceDetection | None = None
        best_score = 0.0
        for detection in detections:
            score = box_mask_match(mask, detection.box_xyxy)
            if score > best_score:
                best_score = score
                best_detection = detection

        if best_detection is None or best_score < tagger.min_match_score:
            continue

        x0, y0, x1, y1 = best_detection.box_xyxy
        bx0, by0, bx1, by1 = [int(round(v)) for v in best_detection.box_xyxy]
        height, width = mask.shape
        bx0 = max(0, min(width, bx0))
        bx1 = max(0, min(width, bx1))
        by0 = max(0, min(height, by0))
        by1 = max(0, min(height, by1))
        if bx1 <= bx0 or by1 <= by0:
            continue
        box_mask = np.zeros(mask.shape, dtype=bool)
        box_mask[by0:by1, bx0:bx1] = True
        inter = int(np.logical_and(mask, box_mask).sum())
        mask_in_box = inter / max(1, int(mask.sum()))
        box_in_mask = inter / max(1, int(box_mask.sum()))
        center_x, center_y = label_anchor(mask)
        center_in_box = bx0 <= center_x <= bx1 and by0 <= center_y <= by1
        if (
            mask_in_box < tagger.min_mask_in_box
            and box_in_mask < tagger.min_box_in_mask
            and not center_in_box
        ):
            continue

        label = best_detection.label
        segment.semantic_tag = label
        segment.tag_candidates = [label]
        segment.tag_source = f"florence2:{args.florence2_model}:{args.florence2_task}"
        segment.tag_box_xyxy = [x0, y0, x1, y1]
        segment.tag_match_score = best_score


def build_tagger(args: argparse.Namespace) -> RamPlusTagger | None:
    if args.tagger != "ram-plus":
        return None
    try:
        return RamPlusTagger(args)
    except RuntimeError as exc:
        print(f"WARNING: {exc}")
        print("WARNING: Falling back to OneFormer majority-vote tags.")
        return None


def retag_segments(
    image_pil: Image.Image,
    image: np.ndarray,
    final_map: np.ndarray,
    segments: list[PanopticSegment],
    args: argparse.Namespace,
) -> None:
    if args.tagger == "florence2":
        apply_florence2_tags(image_pil, final_map, segments, args)
        return

    tagger = build_tagger(args)
    if tagger is None:
        return

    for segment in segments:
        if segment.area < args.tagger_min_area:
            segment.open_world_tag_source = "ram-plus-skipped:small-region"
            continue
        mask = final_map == segment.id
        crop = masked_crop(image, mask, segment.bbox_xywh)
        try:
            tags = tagger.predict(crop)
        except Exception as exc:
            segment.open_world_tag_source = f"ram-plus-error:{type(exc).__name__}"
            continue
        if not tags:
            segment.open_world_tag_source = "ram-plus-empty"
            continue
        segment.open_world_tags = tags
        segment.open_world_tag_source = "ram-plus"
        if args.tagger_apply == "replace-semantic-tag":
            segment.semantic_tag = tags[0]
            segment.tag_candidates = tags
            segment.tag_source = "ram-plus"


def export_segments(
    final_map: np.ndarray,
    coarse_segments: dict[int, CoarseSegment],
    refined: dict[int, RefinedMask],
    output_dir: Path,
    label_source: str,
) -> list[PanopticSegment]:
    mask_dir = output_dir / "masks"
    segments: list[PanopticSegment] = []
    for seg_id in sorted(int(v) for v in np.unique(final_map) if int(v) > 0):
        mask = final_map == seg_id
        area = int(mask.sum())
        if area == 0:
            continue
        coarse = coarse_segments.get(
            seg_id,
            CoarseSegment(seg_id, seg_id, -1, "unknown", 0.0, area),
        )
        refined_mask = refined.get(seg_id)
        mask_path = mask_dir / f"{seg_id:04d}_{sanitize_name(coarse.label)}.png"
        save_mask(mask, mask_path)
        segments.append(
            PanopticSegment(
                id=seg_id,
                label=coarse.label,
                semantic_tag=coarse.label,
                tag_candidates=[coarse.label],
                open_world_tags=[],
                label_source=label_source,
                tag_source=label_source,
                open_world_tag_source=None,
                fallback_tag=coarse.label,
                tag_box_xyxy=None,
                tag_match_score=None,
                area=area,
                bbox_xywh=bbox_xywh_from_mask(mask),
                score=float(coarse.score),
                mask_path=str(mask_path.relative_to(output_dir)),
                refined_by_sam2=refined_mask is not None,
                sam_score=refined_mask.sam_score if refined_mask else None,
                sam_iou_with_coarse=refined_mask.iou_with_coarse if refined_mask else None,
            )
        )
    return segments


def validate_coverage(id_map: np.ndarray, image_shape: tuple[int, int]) -> dict[str, int | bool]:
    height, width = image_shape
    nonzero_pixels = int((id_map > 0).sum())
    total_pixels = int(height * width)
    return {
        "height": height,
        "width": width,
        "total_pixels": total_pixels,
        "nonzero_pixels": nonzero_pixels,
        "all_pixels_assigned": nonzero_pixels == total_pixels,
        "num_segments": int(len([v for v in np.unique(id_map) if int(v) > 0])),
    }


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pil_image, image = load_rgb_image(args.image)
    height, width = image.shape[:2]
    device = torch.device(args.device)
    torch.set_grad_enabled(False)

    oneformer_map, oneformer_segments, oneformer_label_source = run_oneformer(
        image=pil_image,
        size_hw=(height, width),
        model_id=args.coarse_model,
        device=device,
        threshold=args.coarse_threshold,
        mask_threshold=args.coarse_mask_threshold,
        overlap_threshold=args.coarse_overlap_threshold,
    )

    if args.coarse_source == "florence2-guided-sam2":
        coarse_map, coarse_segments, label_source = run_florence2_guided_sam2(
            image_pil=pil_image,
            image=image,
            fallback_map=oneformer_map,
            fallback_segments=oneformer_segments,
            args=args,
        )
    elif args.coarse_source == "sam2-amg-merge":
        coarse_map, coarse_segments, label_source = run_sam2_amg_merge(
            image=image,
            fallback_map=oneformer_map,
            fallback_segments=oneformer_segments,
            args=args,
        )
    elif args.coarse_source == "sam2-amg":
        coarse_map, coarse_segments, label_source = run_sam2_amg_primary(
            image=image,
            fallback_map=oneformer_map,
            fallback_segments=oneformer_segments,
            args=args,
        )
    else:
        coarse_map, coarse_segments, label_source = (
            oneformer_map,
            oneformer_segments,
            oneformer_label_source,
        )

    refined: dict[int, RefinedMask] = {}
    if not args.disable_sam_refine:
        refined = refine_segments_with_sam2(image, coarse_map, coarse_segments, args)

    final_map = compose_dense_map(
        coarse_map=coarse_map,
        coarse_segments=coarse_segments,
        refined=refined,
        boundary_dilation=args.refine_boundary_dilation,
    )
    segments = export_segments(final_map, coarse_segments, refined, args.output, label_source)
    retag_segments(pil_image, image, final_map, segments, args)

    save_panoptic_id(final_map, args.output / "panoptic_id.png")
    save_overlay(image, final_map, args.output / "overlay.png", args.overlay_alpha)
    save_tagged_overlay(
        image=image,
        id_map=final_map,
        segments=segments,
        path=args.output / "semantic_overlay.png",
        alpha=args.overlay_alpha,
        min_label_area=args.min_label_area,
    )

    coverage = validate_coverage(final_map, (height, width))
    if not coverage["all_pixels_assigned"]:
        raise RuntimeError("Internal error: final panoptic map contains unassigned pixels.")

    result = {
        "image": str(args.image),
        "coarse_source": args.coarse_source,
        "coarse_model": args.coarse_model,
        "sam2_model": (
            args.sam2_model
            if args.coarse_source == "sam2-amg" or not args.disable_sam_refine
            else None
        ),
        "coverage": coverage,
        "segments": [asdict(segment) for segment in segments],
    }
    (args.output / "segments.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2)
    )
    print(
        f"Wrote dense panoptic map with {len(segments)} segments to {args.output} "
        f"({coverage['nonzero_pixels']}/{coverage['total_pixels']} pixels assigned)."
    )


if __name__ == "__main__":
    main()

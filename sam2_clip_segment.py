#!/usr/bin/env python3
"""Open-vocabulary global semantic segmentation with SAM2 masks + CLIP tags."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


DEFAULT_PROMPTS = (
    "a photo of a {label}",
    "a photo of the {label}",
    "a cropped photo of a {label}",
    "a close-up photo of a {label}",
)


@dataclass
class SegmentResult:
    id: int
    label: str
    score: float
    bbox_xywh: list[float]
    area: int
    mask_path: str
    crop_path: str
    topk: list[dict[str, float | str]]
    sam_predicted_iou: float | None
    sam_stability_score: float | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate full-image SAM2 masks and tag each mask with CLIP."
    )
    parser.add_argument("--image", required=True, type=Path, help="Input image path.")
    parser.add_argument(
        "--labels",
        required=True,
        help="Comma-separated labels or a text file with one label per line.",
    )
    parser.add_argument("--output", default=Path("outputs"), type=Path)
    parser.add_argument(
        "--sam2-model",
        default="facebook/sam2.1-hiera-large",
        help="SAM2 Hugging Face model id.",
    )
    parser.add_argument(
        "--clip-model",
        default="openai/clip-vit-large-patch14",
        help="CLIP Hugging Face model id.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--points-per-side", default=32, type=int)
    parser.add_argument("--points-per-batch", default=64, type=int)
    parser.add_argument("--pred-iou-thresh", default=0.8, type=float)
    parser.add_argument("--stability-score-thresh", default=0.95, type=float)
    parser.add_argument("--min-mask-region-area", default=100, type=int)
    parser.add_argument("--min-area", default=100, type=int, help="Drop tiny masks.")
    parser.add_argument("--max-masks", default=0, type=int, help="0 means no limit.")
    parser.add_argument("--topk", default=5, type=int)
    parser.add_argument(
        "--crop-padding",
        default=0.08,
        type=float,
        help="Padding ratio relative to bbox max side.",
    )
    parser.add_argument(
        "--crop-mode",
        choices=("masked", "bbox"),
        default="masked",
        help="masked reduces background leakage; bbox keeps raw crop context.",
    )
    parser.add_argument("--background", default=127, type=int)
    parser.add_argument("--overlay-alpha", default=0.45, type=float)
    return parser.parse_args()


def load_labels(label_arg: str) -> list[str]:
    candidate = Path(label_arg)
    if candidate.exists():
        labels = [line.strip() for line in candidate.read_text().splitlines()]
    else:
        labels = [part.strip() for part in label_arg.split(",")]
    labels = [label for label in labels if label]
    if not labels:
        raise ValueError("Label set is empty.")
    return labels


def load_rgb_image(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    return np.asarray(image)


def build_sam2_generator(args: argparse.Namespace):
    try:
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency `sam2`. Install with:\n"
            "  pip install git+https://github.com/facebookresearch/sam2.git"
        ) from exc

    return SAM2AutomaticMaskGenerator.from_pretrained(
        args.sam2_model,
        device=args.device,
        points_per_side=args.points_per_side,
        points_per_batch=args.points_per_batch,
        pred_iou_thresh=args.pred_iou_thresh,
        stability_score_thresh=args.stability_score_thresh,
        min_mask_region_area=args.min_mask_region_area,
        output_mode="binary_mask",
    )


def make_text_features(
    model: CLIPModel,
    processor: CLIPProcessor,
    labels: list[str],
    prompts: Iterable[str],
    device: str,
) -> torch.Tensor:
    texts: list[str] = []
    label_slices: list[slice] = []
    start = 0
    for label in labels:
        label_texts = [template.format(label=label) for template in prompts]
        texts.extend(label_texts)
        label_slices.append(slice(start, start + len(label_texts)))
        start += len(label_texts)

    inputs = processor(text=texts, return_tensors="pt", padding=True).to(device)
    with torch.inference_mode():
        features = model.get_text_features(**inputs)
    features = F.normalize(features, dim=-1)

    label_features = []
    for label_slice in label_slices:
        feature = features[label_slice].mean(dim=0)
        label_features.append(F.normalize(feature, dim=0))
    return torch.stack(label_features, dim=0)


def padded_bbox(
    bbox_xywh: Iterable[float], width: int, height: int, padding_ratio: float
) -> tuple[int, int, int, int]:
    x, y, w, h = [float(v) for v in bbox_xywh]
    pad = max(w, h) * padding_ratio
    x0 = max(0, int(np.floor(x - pad)))
    y0 = max(0, int(np.floor(y - pad)))
    x1 = min(width, int(np.ceil(x + w + pad)))
    y1 = min(height, int(np.ceil(y + h + pad)))
    return x0, y0, x1, y1


def crop_mask_region(
    image: np.ndarray,
    mask: np.ndarray,
    bbox_xywh: Iterable[float],
    padding_ratio: float,
    mode: str,
    background: int,
) -> Image.Image:
    height, width = image.shape[:2]
    x0, y0, x1, y1 = padded_bbox(bbox_xywh, width, height, padding_ratio)
    crop = image[y0:y1, x0:x1].copy()
    if mode == "masked":
        crop_mask = mask[y0:y1, x0:x1].astype(bool)
        bg = np.full_like(crop, np.clip(background, 0, 255), dtype=np.uint8)
        crop = np.where(crop_mask[..., None], crop, bg)
    return Image.fromarray(crop)


def classify_crops(
    model: CLIPModel,
    processor: CLIPProcessor,
    crops: list[Image.Image],
    text_features: torch.Tensor,
    device: str,
    batch_size: int = 32,
) -> torch.Tensor:
    scores = []
    logit_scale = model.logit_scale.exp().detach()
    for start in range(0, len(crops), batch_size):
        batch = crops[start : start + batch_size]
        inputs = processor(images=batch, return_tensors="pt").to(device)
        with torch.inference_mode():
            image_features = model.get_image_features(**inputs)
        image_features = F.normalize(image_features, dim=-1)
        scores.append((logit_scale * image_features @ text_features.T).softmax(dim=-1))
    return torch.cat(scores, dim=0)


def save_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255)).save(path)


def save_overlay(
    image: np.ndarray, results: list[tuple[np.ndarray, str]], path: Path, alpha: float
) -> None:
    rng = np.random.default_rng(7)
    overlay = image.copy().astype(np.float32)
    for mask, _label in results:
        color = rng.integers(32, 256, size=3).astype(np.float32)
        overlay[mask] = overlay[mask] * (1.0 - alpha) + color * alpha
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)).save(path)


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    labels = load_labels(args.labels)
    image = load_rgb_image(args.image)

    torch.set_grad_enabled(False)
    device = torch.device(args.device)

    sam_generator = build_sam2_generator(args)
    with torch.inference_mode(), torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        masks = sam_generator.generate(image)

    masks = [m for m in masks if int(m.get("area", 0)) >= args.min_area]
    masks.sort(key=lambda m: int(m.get("area", 0)), reverse=True)
    if args.max_masks > 0:
        masks = masks[: args.max_masks]

    clip_model = CLIPModel.from_pretrained(args.clip_model).to(device).eval()
    processor = CLIPProcessor.from_pretrained(args.clip_model)
    text_features = make_text_features(
        clip_model, processor, labels, DEFAULT_PROMPTS, str(device)
    )

    crops = [
        crop_mask_region(
            image=image,
            mask=mask_record["segmentation"],
            bbox_xywh=mask_record["bbox"],
            padding_ratio=args.crop_padding,
            mode=args.crop_mode,
            background=args.background,
        )
        for mask_record in masks
    ]
    probs = classify_crops(clip_model, processor, crops, text_features, str(device))

    mask_dir = args.output / "masks"
    crop_dir = args.output / "crops"
    records: list[SegmentResult] = []
    overlay_items: list[tuple[np.ndarray, str]] = []
    topk = min(args.topk, len(labels))

    for idx, (mask_record, crop, prob) in enumerate(zip(masks, crops, probs)):
        top_scores, top_indices = torch.topk(prob, k=topk)
        best_idx = int(top_indices[0].item())
        mask = mask_record["segmentation"].astype(bool)
        mask_path = mask_dir / f"{idx:04d}_{labels[best_idx]}.png"
        crop_path = crop_dir / f"{idx:04d}_{labels[best_idx]}.jpg"
        save_mask(mask, mask_path)
        crop_path.parent.mkdir(parents=True, exist_ok=True)
        crop.save(crop_path, quality=95)

        records.append(
            SegmentResult(
                id=idx,
                label=labels[best_idx],
                score=float(top_scores[0].item()),
                bbox_xywh=[float(v) for v in mask_record["bbox"]],
                area=int(mask_record["area"]),
                mask_path=str(mask_path.relative_to(args.output)),
                crop_path=str(crop_path.relative_to(args.output)),
                topk=[
                    {
                        "label": labels[int(label_idx.item())],
                        "score": float(label_score.item()),
                    }
                    for label_score, label_idx in zip(top_scores, top_indices)
                ],
                sam_predicted_iou=(
                    float(mask_record["predicted_iou"])
                    if "predicted_iou" in mask_record
                    else None
                ),
                sam_stability_score=(
                    float(mask_record["stability_score"])
                    if "stability_score" in mask_record
                    else None
                ),
            )
        )
        overlay_items.append((mask, labels[best_idx]))

    result_json = {
        "image": str(args.image),
        "labels": labels,
        "sam2_model": args.sam2_model,
        "clip_model": args.clip_model,
        "num_masks": len(records),
        "segments": [asdict(record) for record in records],
    }
    (args.output / "segments.json").write_text(
        json.dumps(result_json, ensure_ascii=False, indent=2)
    )
    save_overlay(image, overlay_items, args.output / "overlay.png", args.overlay_alpha)
    print(f"Wrote {len(records)} tagged masks to {args.output}")


if __name__ == "__main__":
    main()

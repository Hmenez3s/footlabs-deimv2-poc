#!/usr/bin/env python3
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torchvision.ops import box_convert, box_iou


SIZES = (896, 1024)
TOPK_VALUES = (256, 512, 1024)
THRESHOLD = 0.25
MATCH_IOU = 0.5


def load_ground_truth(label_path):
    rows = [line.split() for line in label_path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if len(rows) != 1 or len(rows[0]) != 5:
        raise ValueError(f'{label_path}: expected exactly one YOLO label row')
    class_id, *coords = rows[0]
    values = [float(value) for value in coords]
    if class_id != '0' or not all(np.isfinite(value) for value in values):
        raise ValueError(f'{label_path}: expected one finite class-0 YOLO label')
    cx, cy, width, height = values
    box = [cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2]
    if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1 and
            0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
        raise ValueError(f'{label_path}: normalized box is outside valid bounds')
    return box


def selection_mask(indices, grid, expected_k):
    height, width = grid
    if height <= 0 or width <= 0 or expected_k > height * width:
        raise ValueError(f'Invalid top-k selection grid {grid} for K={expected_k}')
    flat = indices.detach().to(device='cpu', dtype=torch.long).reshape(-1)
    if flat.numel() != expected_k or (flat < 0).any() or (flat >= height * width).any():
        raise ValueError(f'Top-k selection indices are invalid for K={expected_k}, grid={grid}')
    selected = torch.zeros(height * width, dtype=torch.bool)
    selected[flat] = True
    if int(selected.sum()) != expected_k:
        raise ValueError("Top-K selected duplicate indices")
    return selected.reshape(height, width)


def patch_recall(mask, box):
    height, width = mask.shape
    x0, y0, x1, y1 = box
    left = max(0, min(width, int(np.floor(x0 * width))))
    right = max(0, min(width, int(np.ceil(x1 * width))))
    top = max(0, min(height, int(np.floor(y0 * height))))
    bottom = max(0, min(height, int(np.ceil(y1 * height))))
    intersects = torch.zeros_like(mask)
    if right > left and bottom > top:
        xs0 = torch.arange(left, right, dtype=torch.float64) / width
        xs1 = torch.arange(left + 1, right + 1, dtype=torch.float64) / width
        ys0 = torch.arange(top, bottom, dtype=torch.float64) / height
        ys1 = torch.arange(top + 1, bottom + 1, dtype=torch.float64) / height
        overlaps_x = (xs0[None, :] < x1) & (xs1[None, :] > x0)
        overlaps_y = (ys0[:, None] < y1) & (ys1[:, None] > y0)
        intersects[top:bottom, left:right] = overlaps_y & overlaps_x
    return bool((mask & intersects).any())


def detection_count(prediction):
    return int((prediction['scores'] >= THRESHOLD).sum())


def matched_ground_truth_score(prediction, ground_truth):
    boxes = prediction['boxes'].float()
    if not len(boxes):
        return None
    normalized = box_convert(boxes, 'cxcywh', 'xyxy').clamp(0, 1)
    gt = torch.tensor([ground_truth], dtype=normalized.dtype)
    overlaps = box_iou(normalized, gt).squeeze(1)
    scores = prediction['scores']
    matches = (overlaps >= MATCH_IOU) & (scores >= THRESHOLD)
    return float(scores[matches].max()) if matches.any() else None


def draw_detection_panel(image, prediction, title, size=(560, 420)):
    panel = image.copy()
    panel.thumbnail(size, Image.Resampling.LANCZOS)
    scale_x, scale_y = panel.width / image.width, panel.height / image.height
    draw = ImageDraw.Draw(panel)
    draw.text((5, 5), title, fill='white', stroke_width=2, stroke_fill='black')
    for box, score in zip(prediction['xyxy'].tolist(), prediction['kept_scores'].tolist()):
        x0, y0, x1, y1 = box
        coords = (x0 * scale_x, y0 * scale_y, x1 * scale_x, y1 * scale_y)
        draw.rectangle(coords, outline='#ffdd40', width=2)
        draw.text((coords[0], max(20, coords[1] - 13)), f'{score:.2f}', fill='#ffdd40', stroke_width=2, stroke_fill='black')
    return panel


def draw_patch_mask(image, kept, title, size=(560, 420)):
    panel = image.copy()
    panel.thumbnail(size, Image.Resampling.LANCZOS)
    panel = panel.convert('RGBA')
    overlay = Image.new('RGBA', panel.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    rows, columns = kept.shape
    for row in range(rows):
        for column in range(columns):
            if not kept[row, column]:
                x0 = column * panel.width / columns
                y0 = row * panel.height / rows
                x1 = (column + 1) * panel.width / columns
                y1 = (row + 1) * panel.height / rows
                draw.rectangle((x0, y0, x1, y1), fill=(20, 20, 24, 155))
    panel.alpha_composite(overlay)
    ImageDraw.Draw(panel).text((5, 5), title, fill='white', stroke_width=2, stroke_fill='black')
    return panel.convert('RGB')


def save_comparison(image, predictions, kept, gt_box, output):
    layout = (("level1-300", None), *((f"topk-{k}", kept[f"topk-{k}"]) for k in TOPK_VALUES))
    panels = []
    for name, mask in layout:
        prediction = predictions[name]
        detection = draw_detection_panel(image, prediction, f"{name}: {detection_count(prediction)} detections", size=(460, 340))
        if mask is None:
            visual = image.copy()
            visual.thumbnail((460, 340), Image.Resampling.LANCZOS)
            ImageDraw.Draw(visual).text((5, 5), 'level1-300: all patches', fill='white', stroke_width=2, stroke_fill='black')
        else:
            visual = draw_patch_mask(image, mask, f"{name}: retained patches", size=(460, 340))
        if gt_box is not None:
            left, top, right, bottom = gt_box
            ImageDraw.Draw(visual).rectangle((left * visual.width, top * visual.height, right * visual.width, bottom * visual.height), outline='#41ff61', width=2)
        panels.append((detection, visual))
    width, height = panels[0][0].size
    comparison = Image.new('RGB', (4 * width + 24, 2 * height + 8), '#15171a')
    for i, (detection, visual) in enumerate(panels):
        comparison.paste(detection, (i * (width + 8), 0))
        comparison.paste(visual, (i * (width + 8), height + 8))
    comparison.save(output)


def summarize(frames, presets):
    summary = {}
    for preset in presets:
        frame_metrics = [frame['presets'][preset] for frame in frames]
        scores = [metric['gt_matched_score'] for metric in frame_metrics if metric['gt_matched_score'] is not None]
        summary[preset] = {
            'detections_ge_0_25': sum(metric['detections_ge_0_25'] for metric in frame_metrics),
            'level1_300_paired': {
                'baseline_count': sum(metric['paired']['baseline_count'] for metric in frame_metrics),
                'count': sum(metric['paired']['count'] for metric in frame_metrics),
                'matched': sum(metric['paired']['matched'] for metric in frame_metrics),
                'baseline_unmatched': sum(metric['paired']['baseline_unmatched'] for metric in frame_metrics),
                'unmatched': sum(metric['paired']['unmatched'] for metric in frame_metrics),
                'mean_iou': (sum(metric['paired']['iou_sum'] for metric in frame_metrics) /
                             sum(metric['paired']['matched'] for metric in frame_metrics))
                            if sum(metric['paired']['matched'] for metric in frame_metrics) else None,
            },
            'gt_score_at_iou_ge_0_5': {
                'hit_frames': len(scores), 'denominator_frames': len(frame_metrics),
                'mean_over_matched': sum(scores) / len(scores) if scores else None,
            },
            'label_patch_recall': {
                'frames_with_kept_intersection': sum(metric['label_patch_intersection'] is True for metric in frame_metrics),
                'denominator_frames': sum(metric['label_patch_intersection'] is not None for metric in frame_metrics),
            } if any(metric['label_patch_intersection'] is not None for metric in frame_metrics) else None,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description='Compare TopK pruning against dense level1-300 on eight frames.')
    parser.add_argument('frames', nargs=8, type=Path)
    parser.add_argument('--labels-dir', type=Path)
    parser.add_argument('--sizes', nargs='+', type=int, choices=SIZES, default=[896, 1024])
    parser.add_argument('--weights', type=Path, default=Path('weights/deimv2_s_coco.safetensors'))
    parser.add_argument('--out-dir', required=True, type=Path)
    args = parser.parse_args()
    if len(set(args.sizes)) != len(args.sizes):
        parser.error('Duplicate resolutions')
    if len({path.read_bytes() for path in args.frames}) != len(args.frames):
        parser.error('Input frames must have distinct contents')
    if args.out_dir.exists():
        parser.error(f'Output directory already exists: {args.out_dir}')

    labels = None
    if args.labels_dir is not None:
        labels = []
        for frame_path in args.frames:
            label_path = args.labels_dir / f'{frame_path.stem}.txt'
            if not label_path.is_file():
                parser.error(f'Missing requested label file: {label_path}')
            try:
                labels.append(load_ground_truth(label_path))
            except (OSError, ValueError) as error:
                parser.error(str(error))

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.model import build_variant
    from src.topk_pruning import get_topk_selection
    from scripts.compare_outputs import network_input, paired_metrics, predict

    if torch.cuda.device_count() != 1 or 'RTX 3060' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Expose only the RTX 3060 to CUDA')
    args.out_dir.mkdir(parents=True, exist_ok=False)
    images = []
    for path in args.frames:
        with Image.open(path) as source:
            images.append(source.convert('RGB'))
    digests = [hashlib.sha256(path.read_bytes()).hexdigest() for path in args.frames]
    result = {
        'frames': [{'file': path.name, 'sha256': digest, 'native_size': image.size}
                   for path, digest, image in zip(args.frames, digests, images)],
        'weights_sha256': hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        'score_threshold': THRESHOLD, 'gt_match_iou': MATCH_IOU,
        'labels': 'yolo-class-0' if labels is not None else 'baseline-highest-ge-0.25 proxy; not ground truth',
        'torch': torch.__version__, 'resolutions': [],
    }

    for size in args.sizes:
        dense = build_variant('level1', size, args.weights, queries=300)
        dense.model.to('cuda').eval()
        inputs = [network_input(image, size) for image in images]
        baseline_predictions = [predict(dense, image_input, image.size, THRESHOLD)
                                for image, image_input in zip(images, inputs)]
        variants = {'level1-300': {'preset': 'level1', 'queries': 300, 'k': None}}
        predictions = {'level1-300': baseline_predictions}
        selections = {}
        for k in TOPK_VALUES:
            name = f'topk-{k}'
            variant = build_variant('topk', size, args.weights, queries=300, k=k)
            variant.model.to('cuda').eval()
            variant_predictions, variant_selections = [], []
            for image, image_input in zip(images, inputs):
                prediction = predict(variant, image_input, image.size, THRESHOLD)
                indices, grid = get_topk_selection(variant.model.backbone.dinov3)
                variant_predictions.append(prediction)
                variant_selections.append(selection_mask(indices, grid, k))
            predictions[name] = variant_predictions
            selections[name] = variant_selections
            variants[name] = {'preset': 'topk', 'queries': 300, 'k': k}
            del variant

        frames = []
        for index, (image, baseline_prediction) in enumerate(zip(images, baseline_predictions)):
            if labels is None:
                proxy = baseline_prediction['kept_scores']
                gt_box = None
                proxy_score = float(proxy.max()) if len(proxy) else None
                if len(proxy):
                    gt_box = (baseline_prediction['xyxy'][proxy.argmax()] /
                              torch.tensor([image.width, image.height, image.width, image.height])).tolist()
            else:
                gt_box = labels[index]
                proxy_score = None
            per_preset = {}
            overlay = args.out_dir / f'{size}-frame-{index + 1:02}.png'
            save_comparison(image, {key: value[index] for key, value in predictions.items()},
                            {key: value[index] for key, value in selections.items()}, gt_box, overlay)
            for name in (f'topk-{k}' for k in TOPK_VALUES):
                prediction = predictions[name][index]
                kept = selections[name][index]
                per_preset[name] = {
                    'detections_ge_0_25': detection_count(prediction),
                    'paired': paired_metrics(baseline_prediction, prediction, MATCH_IOU),
                    'gt_matched_score': matched_ground_truth_score(prediction, gt_box) if gt_box is not None else None,
                    'label_patch_intersection': patch_recall(kept, gt_box) if gt_box is not None else None,
                    'proxy_baseline_highest_score': proxy_score if labels is None else None,
                }
            frames.append({
                'frame': index + 1,
                'level1_300_detections_ge_0_25': detection_count(baseline_prediction),
                'label_box_normalized_xyxy': gt_box,
                'proxy_baseline_highest_score': proxy_score if labels is None else None,
                'presets': per_preset,
                'level1_300_gt_matched_score': matched_ground_truth_score(baseline_prediction, gt_box) if gt_box else None,
                'overlay': overlay.name,
            })
        proxy_scores = [frame['proxy_baseline_highest_score'] for frame in frames
                        if frame['proxy_baseline_highest_score'] is not None]
        result['resolutions'].append({
            'size': size, 'variants': variants,
            'level1_300_detections_ge_0_25': sum(detection_count(prediction) for prediction in baseline_predictions),
            'baseline_highest_ge_0_25_proxy': {
                'hit_frames': len(proxy_scores), 'denominator_frames': len(frames),
                'mean_over_hit_frames': sum(proxy_scores) / len(proxy_scores) if proxy_scores else None,
            } if labels is None else None,
            'label_patch_recall_baseline_all_patches': {'frames_with_intersection': 8, 'denominator_frames': 8} if labels else None,
            'level1_300_gt_scores': [f['level1_300_gt_matched_score'] for f in frames],
            'summary': summarize(frames, [f'topk-{k}' for k in TOPK_VALUES]),
            'frames': frames,
        })
        print(f'{size}: compared {len(frames)} frames', flush=True)
        del dense

    (args.out_dir / 'summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

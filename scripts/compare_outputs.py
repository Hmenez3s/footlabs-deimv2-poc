#!/usr/bin/env python3
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
import torch
from torchvision.ops import box_convert, box_iou

CASES = (
    ('baseline', 'baseline', 300, 'fp32'),
    ('level1-control', 'level1', 300, 'fp32'),
    ('level1-300', 'level1', 300, 'bf16'),
    ('level1-25', 'level1', 25, 'bf16'),
)
SIZES = (640, 896, 1024)


def network_input(image, size):
    pixels = np.array(image.resize((size, size), Image.Resampling.BILINEAR))
    inputs = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).to('cuda', torch.float32) / 255
    mean = inputs.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = inputs.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (inputs - mean) / std


def predict(variant, inputs, native_size, threshold):
    with torch.inference_mode():
        output = variant.forward(inputs)
        logits = output['pred_logits'][0, :, 0].float().cpu()
        boxes = output['pred_boxes'][0].float().cpu()
    if not torch.isfinite(logits).all() or not torch.isfinite(boxes).all():
        raise ValueError('Detector produced non-finite logits or boxes')
    scores = logits.sigmoid()
    kept = scores >= threshold
    width, height = native_size
    xyxy = box_convert(boxes[kept], 'cxcywh', 'xyxy').clamp(0, 1)
    xyxy *= xyxy.new_tensor([width, height, width, height])
    return {'logits': logits, 'boxes': boxes, 'scores': scores, 'kept_scores': scores[kept], 'xyxy': xyxy}


def paired_metrics(baseline, variant, min_iou):
    left, right = baseline['xyxy'], variant['xyxy']
    raw = None
    if baseline['logits'].shape == variant['logits'].shape:
        raw = {key: {'max_abs': float((baseline[key] - variant[key]).abs().max()),
                     'exact': torch.equal(baseline[key], variant[key])}
               for key in ('logits', 'scores', 'boxes')}

    ious, score_deltas = [], []
    if len(left) and len(right):
        overlap = box_iou(left, right).numpy()
        valid = overlap >= min_iou
        row, column = linear_sum_assignment(overlap + valid * (min(overlap.shape) + 1), maximize=True)
        for i, j in zip(row, column):
            if valid[i, j]:
                ious.append(float(overlap[i, j]))
                score_deltas.append(float((baseline['kept_scores'][i] - variant['kept_scores'][j]).abs()))
    return {
        'baseline_count': len(left), 'count': len(right), 'matched': len(ious),
        'baseline_unmatched': len(left) - len(ious), 'unmatched': len(right) - len(ious),
        'iou_sum': sum(ious), 'mean_iou': sum(ious) / len(ious) if ious else None,
        'max_matched_score_delta': max(score_deltas, default=None), 'raw': raw,
    }


def draw_comparison(image, predictions, metadata, output):
    preview = image.copy()
    preview.thumbnail((560, 350), Image.Resampling.LANCZOS)
    width, height = preview.size
    sx, sy = width / image.width, height / image.height
    gap, header = 8, 22
    names = ['baseline', 'level1-300', 'level1-25']
    columns = 2
    rows = (len(names) + columns - 1) // columns
    sheet = Image.new('RGB', (width * columns + gap, (height + header + gap) * rows), '#15171a')
    draw = ImageDraw.Draw(sheet)
    for i, name in enumerate(names):
        x, y = (i % columns) * (width + gap), (i // columns) * (height + header + gap)
        data = predictions[name]
        info = metadata[name]
        sheet.paste(preview, (x, y + header))
        draw.text((x + 5, y + 4), f'{name}  {info["precision"]}  {len(data["xyxy"])} detections', fill='white')
        for (x0, y0, x1, y1), score in zip(data['xyxy'].tolist(), data['kept_scores'].tolist()):
            a, b = x + x0 * sx, y + header + y0 * sy
            draw.rectangle((a, b, x + x1 * sx, y + header + y1 * sy), outline='#ffdd40', width=2)
            draw.text((a, max(y + header, b - 12)), f'{score:.2f}', fill='#ffdd40', stroke_width=1, stroke_fill='#15171a')
    sheet.save(output)


def summarize(frames):
    summary = {}
    for name in (case[0] for case in CASES[1:]):
        values = [frame['comparisons'][name] for frame in frames]
        matched = sum(x['matched'] for x in values)
        raw = [x['raw'] for x in values]
        summary[name] = {
            **{key: sum(x[key] for x in values) for key in ('baseline_count', 'count', 'matched', 'baseline_unmatched', 'unmatched')},
            'mean_iou': sum(x['iou_sum'] for x in values) / matched if matched else None,
            'max_matched_score_delta': max((x['max_matched_score_delta'] for x in values if x['max_matched_score_delta'] is not None), default=None),
            'raw': {key: {'max_abs': max(x[key]['max_abs'] for x in raw), 'exact_frames': sum(x[key]['exact'] for x in raw)}
                    for key in ('logits', 'scores', 'boxes')} if all(r is not None for r in raw) else None,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description='Compare DEIMv2-S outputs on identical frames without training.')
    parser.add_argument('frames', nargs='+', type=Path)
    parser.add_argument('--sizes', nargs='+', type=int, choices=SIZES, default=[640, 896])
    parser.add_argument('--weights', type=Path, default=Path('weights/deimv2_s_coco.safetensors'))
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--score-threshold', type=float, default=0.25)
    parser.add_argument('--min-iou', type=float, default=0.5)
    args = parser.parse_args()
    if not 1 <= len(args.frames) <= 10 or not 0 < args.min_iou <= 1 or not 0 <= args.score_threshold <= 1:
        parser.error('Supply 1–10 frames and valid score and IoU thresholds')
    if len(set(args.sizes)) != len(args.sizes):
        parser.error('Duplicate resolutions')
    digests = [hashlib.sha256(path.read_bytes()).hexdigest() for path in args.frames]
    if len(set(digests)) != len(digests):
        parser.error('Input frames must have distinct contents')
    if torch.cuda.device_count() != 1 or 'RTX 3060' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Expose only the RTX 3060 to CUDA')

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.model import build_variant

    args.out_dir.mkdir(parents=True, exist_ok=False)
    images = []
    for path in args.frames:
        with Image.open(path) as src:
            images.append(src.convert('RGB'))
    result = {
        'frames': [{'file': p.name, 'sha256': digest, 'native_size': image.size} for p, digest, image in zip(args.frames, digests, images)],
        'weights_sha256': hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        'score_threshold': args.score_threshold, 'min_iou': args.min_iou,
        'device': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'resolutions': [],
    }
    for size in args.sizes:
        per_frame = [{} for _ in images]
        metadata = {}
        inputs = [network_input(image, size) for image in images]
        for name, preset, queries, precision in CASES:
            variant = build_variant(preset, size, args.weights, queries=queries, precision=precision)
            variant.model.to('cuda').eval()
            metadata[name] = {key: getattr(variant, key) for key in ('queries', 'precision', 'backend')}
            for image, image_input, frame in zip(images, inputs, per_frame):
                frame[name] = predict(variant, image_input, image.size, args.score_threshold)
            del variant
        frames = []
        for i, (image, predictions) in enumerate(zip(images, per_frame), 1):
            overlay = f'{size}-frame-{i:02}.png'
            draw_comparison(image, predictions, metadata, args.out_dir / overlay)
            base = predictions['baseline']
            frames.append({'frame': i, 'overlay': overlay, 'comparisons': {
                name: paired_metrics(base, predictions[name], args.min_iou) for name, *_ in CASES[1:]
            }})
        result['resolutions'].append({'size': size, 'variants': metadata, 'summary': summarize(frames), 'frames': frames})
        print(f'{size}: compared {len(frames)} frames', flush=True)
    (args.out_dir / 'summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

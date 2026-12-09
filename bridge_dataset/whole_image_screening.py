"""Re-evaluate the paired-window raw-pixel score on complete images."""

import os

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .anomaly import preprocess, score
from .color_weighted import color_affinities, patch_weights
from .paired_windows import ROOT, save_csv, window_score


LONG_SIDE = 1280
PATCH = 32
VARIANTS = ('unweighted', 'neutral', 'green_blue')


def image_records(positive_root, background_root):
    with (positive_root / 'split_manifest.csv').open(newline='') as stream:
        positives = list(csv.DictReader(stream))
    with (background_root / 'background_manifest.csv').open(newline='') as stream:
        backgrounds = list(csv.DictReader(stream))

    records = []
    for root, rows, positive in ((positive_root, positives, True), (background_root, backgrounds, False)):
        for row in rows:
            label = (root / row['label']).read_text().strip()
            if bool(label) != positive:
                raise ValueError(f"Unexpected label content for {row['stem']}.")
            image = root / row['image']
            records.append(dict(stem=row['stem'], image=image.relative_to(ROOT).as_posix(),
                                split=row['split'] if positive else 'test', positive=positive,
                                source='UAV' if positive else row['source'], sha256=row['image_sha256']))
    if len({row['sha256'] for row in records}) != len(records):
        raise ValueError('The manifests contain duplicate image hashes.')
    return records


def raw_score_map(path):
    with Image.open(path) as image:
        prepared = preprocess(np.asarray(image.convert('RGB')), LONG_SIDE)
    raw = score(prepared, PATCH, 'raw', radius=2, stride=16)
    return prepared[0], raw


def score_image(path):
    rgb, raw = raw_score_map(path)
    scores = {'unweighted': window_score(raw)}
    for variant, affinity in color_affinities(rgb).items():
        scores[variant] = window_score(raw * patch_weights(affinity, PATCH))
    return scores


def summarize(records, variant):
    train = np.array([r[variant] for r in records if r['split'] == 'train' and r['positive']])
    positive = np.array([r[variant] for r in records if r['split'] == 'test' and r['positive']])
    negatives = [r for r in records if r['split'] == 'test' and not r['positive']]
    negative = np.array([r[variant] for r in negatives])
    threshold = float(np.quantile(train, 0.10, method='lower'))
    recalled = int(np.count_nonzero(positive >= threshold))
    alarms = int(np.count_nonzero(negative >= threshold))
    wins = (positive[:, None] > negative) + 0.5 * (positive[:, None] == negative)
    return dict(variant=variant, threshold=threshold, train_positive=len(train),
                train_flagged=int(np.count_nonzero(train >= threshold)),
                test_positive=len(positive), test_positive_flagged=recalled,
                candidate_negative=len(negative), candidate_negative_flagged=alarms,
                recall=recalled / len(positive), candidate_negative_alarm_rate=alarms / len(negative),
                balanced_accuracy=(recalled / len(positive) + 1 - alarms / len(negative)) / 2,
                auroc=float(wins.mean()), candidate_sources={
                    source: dict(images=sum(r['source'] == source for r in negatives),
                                 flagged=sum(r['source'] == source and r[variant] >= threshold
                                             for r in negatives))
                    for source in sorted({r['source'] for r in negatives})})


def plot_scores(records, threshold, destination):
    fig, ax = plt.subplots(figsize=(8.3, 3.2), layout='constrained')
    rng = np.random.default_rng(42)
    groups = [
        ('UAV with annotated defects', True, '#1f638c'),
        ('External candidate backgrounds', False, '#bd6638'),
    ]
    for row, (_, positive, color) in enumerate(groups):
        values = [x['unweighted'] for x in records if x['split'] == 'test' and x['positive'] == positive]
        ax.scatter(values, row + rng.uniform(-0.15, 0.15, len(values)), color=color, alpha=0.65, s=22)
    ax.axvline(threshold, color='#3a3a3a', linestyle='--', label=f'Training cutoff ({threshold:.4f})')
    ax.set(yticks=[0, 1], yticklabels=[label for label, _, _ in groups], ylim=(-0.47, 1.47),
           xlabel='Whole-image score (higher scores are flagged)', title='Test scores for complete images')
    ax.legend(loc='lower right', frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(destination, dpi=170)
    plt.close(fig)


def main():
    out = ROOT / 'reports' / 'whole_image_screening'
    out.mkdir(parents=True, exist_ok=True)
    records = image_records(ROOT / 'data/bridge_yolo_detect_dedup', ROOT / 'data/bridge_yolo_detect_balanced_bg')
    for index, row in enumerate(records, start=1):
        row.update(score_image(ROOT / row['image']))
        if index % 100 == 0 or index == len(records):
            print(f'Scored {index}/{len(records)} images.', flush=True)
    if not all(np.isfinite(row[variant]) for row in records for variant in VARIANTS):
        raise ValueError('A whole-image score was not finite.')

    results = [summarize(records, variant) for variant in VARIANTS]
    for row in records:
        for result in results:
            variant = result['variant']
            row[f'{variant}_flagged'] = int(row[variant] >= result['threshold'])
    save_csv(out / 'image_scores.csv', records)
    (out / 'metrics.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    plot_scores(records, results[0]['threshold'], out / 'test_scores.png')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()

"""Experiment 3b: fixed, soft color priors on the existing paired-window scores."""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .paired_windows import ROOT, METHODS, window_score, paired_metrics, save_csv

VARIANTS = ('unweighted', 'neutral', 'green_blue')
PATCHES = (32, 64, 128)
FLOOR = 0.25


def color_affinities(rgb):
    """Fixed RGB heuristics, not probabilities or a material classifier.

    Channel differences use sRGB values in [0,1], without brightness division.
    Neutral affinity decreases for chroma 0.08..0.30. Green/blue affinity
    decreases for channel dominance 0.03..0.15. No annotation or split input.
    """
    values = np.asarray(rgb, dtype=np.float32) / 255.0
    r, g, b = np.moveaxis(values, -1, 0)
    chroma = values.max(axis=-1) - values.min(axis=-1)
    dominance = np.maximum(g - np.maximum(r, b), b - np.maximum(r, g))
    return {
        'neutral': 1.0 - np.clip((chroma - 0.08) / 0.22, 0, 1),
        'green_blue': 1.0 - np.clip((dominance - 0.03) / 0.12, 0, 1),
    }


def patch_weights(affinity, patch, floor=FLOOR):
    """Mean material affinity over each complete, half-stride score patch."""
    h, w = affinity.shape
    ys, xs = np.meshgrid(np.arange(0, h-patch+1, patch//2),
                         np.arange(0, w-patch+1, patch//2), indexing='ij')
    integral = np.pad(affinity.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    means = (integral[ys+patch, xs+patch] - integral[ys, xs+patch]
             - integral[ys+patch, xs] + integral[ys, xs]) / patch**2
    return np.clip(floor + (1-floor)*means, floor, 1.0)


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def paired_arrays(scores, variant, method, patch, split):
    group = [r for r in scores if r['variant'] == variant and r['method'] == method
             and int(r['patch']) == patch and r['split'] == split]
    pos = {r['stem']: float(r['score']) for r in group if r['kind'] == 'positive'}
    neg = {r['stem']: float(r['score']) for r in group if r['kind'] == 'negative'}
    assert pos.keys() == neg.keys() and pos
    stems = sorted(pos)
    return stems, np.array([pos[s] for s in stems]), np.array([neg[s] for s in stems])


def ranking_values(pos, neg):
    return (pos > neg).astype(float) + 0.5*(pos == neg)


def comparison_figure(metrics):
    rows = [r for r in metrics if r['split'] == 'val' and r['method'] == 'raw' and int(r['patch']) == 32]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout='constrained')
    for ax, key, title in zip(axes, ['recall', 'candidate_negative_fpr', 'paired_ranking'],
                              ['Positive recall (higher is better)', 'Background alarms (lower is better)', 'Positive > paired negative']):
        y = np.array([float(r[key]) for r in rows])
        lo = np.array([float(r[key+'_ci_low']) for r in rows])
        hi = np.array([float(r[key+'_ci_high']) for r in rows])
        ax.bar(range(3), y, color=['#64748b', '#d97706', '#0d9488'])
        ax.errorbar(range(3), y, yerr=[y-lo, hi-y], fmt='none', color='black', capsize=4)
        for i, value in enumerate(y):
            ax.text(i, max(0.05, value-0.1), f'{value:.1%}', ha='center', color='white', fontweight='bold')
        ax.set(xticks=range(3), xticklabels=['Unweighted', 'Neutral', 'Green / blue'], ylim=(0, 1.04), title=title)
    fig.suptitle('Same raw-pixel score, patch 32; 62 validation pairs; thresholds set on training positives')
    return fig


def example_figure(base, stem, kind='negative', patch=32, method='raw'):
    rgb = np.asarray(Image.open(base/'crops'/f'{stem}_{kind}.png').convert('RGB'))
    with np.load(base/'maps'/f'{stem}_{kind}_{patch}.npz') as archive:
        original = archive[method]
    affinities = color_affinities(rgb)
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), layout='constrained')
    axes[0, 0].imshow(rgb); axes[0, 0].set_title(f'{stem}: {kind}')
    im = axes[1, 0].imshow(original, vmin=0, vmax=original.max(), cmap='magma')
    axes[1, 0].set_title(f'Unweighted: {window_score(original):.4f}')
    for col, variant in enumerate(VARIANTS[1:], 1):
        weights = patch_weights(affinities[variant], patch)
        axes[0, col].imshow(weights, vmin=FLOOR, vmax=1, cmap='viridis')
        axes[0, col].set_title(f'{variant}: weights {weights.min():.2f}–{weights.max():.2f}')
        values = original*weights
        axes[1, col].imshow(values, vmin=0, vmax=original.max(), cmap='magma')
        axes[1, col].set_title(f'Weighted: {window_score(values):.4f}')
    for ax in axes.flat:
        ax.axis('off')
    fig.colorbar(im, ax=axes[1, :], shrink=.65, label='Same score scale within this figure')
    fig.suptitle(f'{method}, patch {patch}; top row weights range 0.25–1; maps show patch grid')
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=ROOT/'reports'/'paired_windows')
    parser.add_argument('--output', type=Path, default=ROOT/'reports'/'paired_windows_color')
    args = parser.parse_args()
    base, out = args.baseline.resolve(), args.output.resolve()
    if out.exists():
        raise FileExistsError(f'Output exists: {out}')
    manifest = json.loads((base/'window_manifest.json').read_text())
    included = [r for r in manifest if r['analysis_status'] == 'included']
    assert not ({r['image_sha256'] for r in included if r['split'] == 'train'} &
                {r['image_sha256'] for r in included if r['split'] == 'val'})
    out.mkdir(parents=True)
    (out/'figures').mkdir()
    (out/'INCOMPLETE.txt').write_text('Run has not finished.\n')
    scores, diagnostics, timings = [], [], []
    reference = {(r['stem'], r['kind'], int(r['patch']), r['method']): float(r['score'])
                 for r in read_csv(base/'window_scores.csv')}
    max_baseline_error = 0.0
    for index, row in enumerate(included):
        for kind in ('positive', 'negative'):
            rgb = np.asarray(Image.open(base/'crops'/f"{row['stem']}_{kind}.png").convert('RGB'))
            start = perf_counter()
            affinities = color_affinities(rgb)
            weights = {variant: {p: patch_weights(affinity, p) for p in PATCHES}
                       for variant, affinity in affinities.items()}
            timings.append(dict(stem=row['stem'], kind=kind, color_two_priors_three_grids_ms=(perf_counter()-start)*1000))
            for variant, affinity in affinities.items():
                scores.append(dict(stem=row['stem'], split=row['split'], kind=kind,
                                   variant=variant, patch=0, method='color_only', score=float(affinity.mean())))
            for patch in PATCHES:
                with np.load(base/'maps'/f"{row['stem']}_{kind}_{patch}.npz") as archive:
                    for method in METHODS:
                        original = archive[method]
                        scalar = window_score(original)
                        max_baseline_error = max(max_baseline_error, abs(scalar-reference[(row['stem'], kind, patch, method)]))
                        for variant in VARIANTS:
                            values = original if variant == 'unweighted' else original*weights[variant][patch]
                            assert values.shape == original.shape and np.isfinite(values).all()
                            assert (values >= 0).all() and (values <= original+1e-12).all()
                            scores.append(dict(stem=row['stem'], split=row['split'], kind=kind,
                                               variant=variant, patch=patch, method=method, score=window_score(values)))
                for variant in VARIANTS[1:]:
                    weight = weights[variant][patch]
                    diagnostics.append(dict(stem=row['stem'], split=row['split'], kind=kind, variant=variant,
                                            patch=patch, mean_weight=float(weight.mean()), min_weight=float(weight.min()), max_weight=float(weight.max())))
        if (index+1) % 100 == 0:
            print(f'Weighted {index+1}/{len(included)} pairs', flush=True)
    assert max_baseline_error < 1e-12
    save_csv(out/'window_scores.csv', scores)
    save_csv(out/'weight_diagnostics.csv', diagnostics)
    save_csv(out/'color_timings.csv', timings)
    configs = [(v, m, p) for v in VARIANTS for p in PATCHES for m in METHODS]
    configs += [(v, 'color_only', 0) for v in VARIANTS[1:]]
    metrics, thresholds = [], []
    for variant, method, patch in configs:
        _, positive, _ = paired_arrays(scores, variant, method, patch, 'train')
        threshold = float(np.quantile(positive, .1, method='lower'))
        thresholds.append(dict(variant=variant, method=method, patch=patch, threshold=threshold))
        for split in ('train', 'val'):
            _, pos, neg = paired_arrays(scores, variant, method, patch, split)
            metrics.append(dict(variant=variant, method=method, patch=patch, split=split, threshold=threshold,
                                **paired_metrics(pos, neg, threshold)))
    save_csv(out/'metrics.csv', metrics)
    save_csv(out/'thresholds.csv', thresholds)
    selected = {}
    for variant in VARIANTS:
        candidates = [r for r in metrics if r['split'] == 'train' and r['variant'] == variant and r['method'] != 'color_only']
        chosen = min(candidates, key=lambda r: (r['candidate_negative_fpr'], -r['paired_ranking'], r['patch'], r['method']))
        selected[variant] = {key: chosen[key] for key in ('method', 'patch', 'threshold')}

    # Compare changes on the SAME resampled validation pairs, holding all thresholds fixed.
    baseline = next(r for r in metrics if r['split'] == 'val' and r['variant'] == 'unweighted' and r['method'] == 'raw' and r['patch'] == 32)
    stems, bpos, bneg = paired_arrays(scores, 'unweighted', 'raw', 32, 'val')
    bvalues = {'recall': (bpos >= baseline['threshold']).astype(float),
               'candidate_negative_fpr': (bneg >= baseline['threshold']).astype(float),
               'paired_ranking': ranking_values(bpos, bneg)}
    indices = np.random.default_rng(42).integers(0, len(stems), (1000, len(stems)))
    deltas, decisions, class_rows = [], [], []
    target_classes = {r['stem']: r['pair']['target_class'] for r in included}
    for variant in VARIANTS:
        for comparison, method, patch in [('fixed_raw32', 'raw', 32), ('training_selected', selected[variant]['method'], selected[variant]['patch'])]:
            metric = next(r for r in metrics if r['split'] == 'val' and r['variant'] == variant and r['method'] == method and r['patch'] == patch)
            ordered, pos, neg = paired_arrays(scores, variant, method, patch, 'val')
            assert ordered == stems
            threshold = metric['threshold']
            values = {'recall': (pos >= threshold).astype(float), 'candidate_negative_fpr': (neg >= threshold).astype(float),
                      'paired_ranking': ranking_values(pos, neg)}
            for key, value in values.items():
                diff = value-bvalues[key]
                lo, hi = np.quantile(diff[indices].mean(1), [.025, .975])
                deltas.append(dict(variant=variant, comparison=comparison, method=method, patch=patch, metric=key,
                                   change=float(diff.mean()), ci_low=float(lo), ci_high=float(hi)))
            for i, stem in enumerate(stems):
                decisions.append(dict(stem=stem, variant=variant, comparison=comparison, method=method, patch=patch,
                                      target_class=target_classes[stem], positive_score=float(pos[i]), negative_score=float(neg[i]),
                                      threshold=threshold, positive_flagged=int(pos[i] >= threshold), negative_flagged=int(neg[i] >= threshold),
                                      positive_above_negative=float(values['paired_ranking'][i])))
            for target in sorted(set(target_classes[s] for s in stems)):
                mask = np.array([target_classes[s] == target for s in stems])
                class_rows.append(dict(variant=variant, comparison=comparison, target_class=target, pairs=int(mask.sum()),
                                       positive_flagged=int(values['recall'][mask].sum()), recall=float(values['recall'][mask].mean())))
    save_csv(out/'paired_changes.csv', deltas)
    save_csv(out/'validation_decisions.csv', decisions)
    save_csv(out/'target_class_recall.csv', class_rows)
    config = dict(baseline=str(base), manifest_sha256=hashlib.sha256((base/'window_manifest.json').read_bytes()).hexdigest(),
                  variants=list(VARIANTS), patch_sizes=list(PATCHES), weight_floor=FLOOR,
                  neutral_chroma_ramp=[.08, .30], green_blue_dominance_ramp=[.03, .15],
                  rule='Per-patch mean affinity; weight = .25 + .75*affinity; multiply score map before top-5% mean',
                  threshold_rule='Training-positive 10th percentile, lower; predict positive when score >= threshold',
                  selection_rule='Within each variant: lowest training negative FPR, then highest paired rank, smallest patch, method name',
                  selected_by_training=selected, training_pairs=sum(r['split'] == 'train' for r in included),
                  validation_pairs=len(stems), color_overhead_median_ms=float(np.median([r['color_two_priors_three_grids_ms'] for r in timings])),
                  validation_status='Previously examined in experiment 3; exploratory reuse, not a fresh confirmatory holdout')
    (out/'config.json').write_text(json.dumps(config, indent=2))
    fig = comparison_figure(metrics); fig.savefig(out/'figures'/'fixed_raw32_comparison.png', dpi=160); plt.close(fig)
    # Reuse original score-blind gallery, rather than choosing only successful examples.
    gallery = json.loads((base/'gallery_stems.json').read_text())
    for stem in gallery:
        for kind in ('positive', 'negative'):
            fig = example_figure(base, stem, kind)
            fig.savefig(out/'figures'/f'{stem}_{kind}.png', dpi=110); plt.close(fig)
    (out/'checks.json').write_text(json.dumps(dict(status='passed', pairs=len(included), scores=len(scores),
        baseline_max_absolute_error=max_baseline_error, finite_nonnegative_scores=True, weights_bounded=True,
        identical_crop_pairs=True, no_exact_hash_overlap=True), indent=2))
    (out/'INCOMPLETE.txt').unlink()
    print(json.dumps(config, indent=2))
    print('Validation raw32 and color-only:')
    for row in metrics:
        if row['split'] == 'val' and ((row['method'] == 'raw' and row['patch'] == 32) or row['method'] == 'color_only'):
            print({k: row[k] for k in ['variant', 'method', 'patch', 'recall', 'candidate_negative_fpr', 'paired_ranking', 'auc']})


if __name__ == '__main__':
    main()

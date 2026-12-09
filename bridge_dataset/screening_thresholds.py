"""Compare fixed and image-adaptive cutoffs on the whole-image screening split."""

import csv
import json

from .whole_image_screening import ROOT, raw_score_map, window_score, save_csv, np, plt


METHODS = {
    'absolute': 'Fixed raw score',
    'median_offset': 'Image median + offset',
    'median_mad': 'Image median + scaled MAD',
}
QUANTILES = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)


def operating_points(thresholds, positive, negative):
    found = np.count_nonzero(positive >= thresholds[:, None], axis=1)
    alarms = np.count_nonzero(negative >= thresholds[:, None], axis=1)
    return found, alarms


def evaluate(records, method):
    train = np.array([row[method] for row in records if row['split'] == 'train'])
    positive = np.array([row[method] for row in records if row['split'] == 'test' and row['positive']])
    negative = np.array([row[method] for row in records if row['split'] == 'test' and not row['positive']])
    cutoffs = np.quantile(train, QUANTILES, method='lower')
    found, alarms = operating_points(cutoffs, positive, negative)
    calibrated = [dict(method=method, nominal_train_recall=round(1 - q, 2), cutoff=float(cutoff),
                       train_retained=int((train >= cutoff).sum()), train_total=len(train),
                       defects_retained=int(p), defect_total=len(positive),
                       backgrounds_filtered=int(len(negative) - n), background_total=len(negative))
                  for q, cutoff, p, n in zip(QUANTILES, cutoffs, found, alarms)]

    thresholds = np.unique(np.concatenate((positive, negative)))[::-1]
    thresholds = np.r_[np.nextafter(thresholds[0], np.inf), thresholds]
    found, alarms = operating_points(thresholds, positive, negative)
    tpr, fpr = found / len(positive), alarms / len(negative)
    # Prefer higher recall if multiple cutoffs have the same balanced accuracy.
    best = np.flatnonzero(np.isclose(tpr - fpr, np.max(tpr - fpr), atol=1e-12, rtol=0))[-1]
    auc = np.mean((positive[:, None] > negative) + .5 * (positive[:, None] == negative))
    summary = dict(method=method, auroc=float(auc),
                   best_test_balanced_accuracy=float((1 + tpr[best] - fpr[best]) / 2),
                   best_test_cutoff=float(thresholds[best]),
                   best_test_defects_retained=int(found[best]),
                   best_test_backgrounds_filtered=int(len(negative) - alarms[best]))
    return calibrated, summary, (fpr, tpr)


def main():
    out = ROOT / 'reports' / 'whole_image_screening'
    with (out / 'image_scores.csv').open(newline='') as stream:
        original = list(csv.DictReader(stream))
    records = []
    for index, row in enumerate(original, start=1):
        _, raw = raw_score_map(ROOT / row['image'])
        tail = window_score(raw)
        if not np.isclose(tail, float(row['unweighted']), rtol=0, atol=1e-10):
            raise ValueError(f"Raw score changed for {row['stem']}.")
        median = float(np.median(raw))
        mad_scale = float(1.4826 * np.median(np.abs(raw - median)))
        records.append(dict(stem=row['stem'], split=row['split'], positive=row['positive'] == 'True',
                            source=row['source'], sha256=row['sha256'], patch_median=median,
                            mad_scale=mad_scale, absolute=tail, median_offset=tail - median,
                            median_mad=(tail - median) / max(mad_scale, 1e-6)))
        if index % 100 == 0 or index == len(original):
            print(f'Scored {index}/{len(original)} images.', flush=True)

    save_csv(out / 'adaptive_image_scores.csv', records)
    summary_rows, calibrated_rows = [], []
    fig, ax = plt.subplots(figsize=(6.7, 5.1), layout='constrained')
    for method, label in METHODS.items():
        calibrated, summary, (fpr, tpr) = evaluate(records, method)
        calibrated_rows.extend(calibrated)
        summary_rows.append(summary)
        (line,) = ax.plot(fpr, tpr, label=f"{label} (AUROC {summary['auroc']:.3f})")
        point = calibrated[0]
        ax.scatter(1 - point['backgrounds_filtered'] / point['background_total'],
                   point['defects_retained'] / point['defect_total'], color=line.get_color(), zorder=3)
    save_csv(out / 'threshold_sweep.csv', calibrated_rows)
    (out / 'threshold_summary.json').write_text(json.dumps(summary_rows, indent=2) + '\n', encoding='utf-8')
    ax.plot([0, 1], [0, 1], linestyle=':', color='0.55')
    ax.set(xlim=(0, 1.01), ylim=(0, 1.01), xlabel='Candidate backgrounds flagged (fraction)',
           ylabel='Defect images retained (fraction)', title='Threshold tradeoffs on complete images')
    ax.legend(loc='upper left', frameon=False, fontsize='small', title='Dots mark the 90%-training-recall cutoff')
    fig.savefig(out / 'threshold_tradeoff.png', dpi=170)
    plt.close(fig)
    print(json.dumps(summary_rows, indent=2), flush=True)


if __name__ == '__main__':
    main()

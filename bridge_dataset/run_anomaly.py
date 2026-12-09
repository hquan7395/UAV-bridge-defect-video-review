"""Run a small CPU experiment: python -m bridge_dataset.run_anomaly."""
import os
# Fixed CPU thread budget, before importing NumPy/BLAS.
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_key] = "1"
import argparse
import json
import platform
import random
import time
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .data import load_dataset, write_csv, ensure_separate_output
from .anomaly import (METHODS, preprocess, score, projection_matrix, train_size_statistics,
                      percentiles, comparison_figure, timing_figure, size_distribution_figure, patch_comparison_figure)

ROOT = Path(__file__).resolve().parents[1]


def csv(path, rows):
    write_csv(path, rows, list(rows[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"reports"/"local_anomaly")
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--projection-dim", type=int, default=64)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if args.radius < 1 or args.projection_dim < 1 or args.repetitions < 2:
        parser.error("Need positive radius/dimension and at least two repetitions.")
    out = args.output.resolve()
    source = ROOT/"data"/"01_curated_dataset_images_annotations"
    ensure_separate_output(out, source)
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    out.mkdir(parents=True)
    (out/"figures").mkdir()
    (out/"scores").mkdir()
    dataset = load_dataset(source)
    if dataset.errors:
        raise ValueError("Resolve loading errors before running the experiment.")
    manifest = json.loads((ROOT/"data"/"bridge_yolo"/"split_manifest.json").read_text())
    training = {r["stem"] for r in manifest["samples"] if r["split"] == "train"}
    validation = sorted(r["stem"] for r in manifest["samples"] if r["split"] == "val")
    assert not training.intersection(validation)
    selected = random.Random(42).sample(validation, min(6, len(validation)))
    lookup = {s.stem:s for s in dataset.samples}
    samples = [lookup[s] for s in selected]
    # Candidate set retained only after inspecting these training-only distributions.
    statistics = [r for size in (640,1280) for r in train_size_statistics(dataset, training, size)]
    csv(out/"train_region_sizes.csv", statistics)
    stats = [r for size in (640,1280) for r in percentiles([r for r in statistics if r["longest"] == size])]
    csv(out/"train_percentiles.csv", stats)
    for metric in ('area_px2','box_width_px','box_height_px','box_short_px','box_long_px'):
        fig=size_distribution_figure([r for r in statistics if r['longest']==640],metric)
        fig.savefig(out/'figures'/f'train_{metric}.png',dpi=140)
        plt.close(fig)
    patches = {640:[16,32,64], 1280:[32,64,128]}
    print("Training size percentiles:", [r for r in stats if r['class_name']=='All'], flush=True)
    matrices, setup = {}, []
    for patch in sorted({p for ps in patches.values() for p in ps}):
        start = time.perf_counter()
        matrices[patch] = projection_matrix(patch, args.projection_dim)
        setup.append(dict(patch=patch,input_dimension=patch*patch,output_dimension=args.projection_dim,seed=42,setup_ms=(time.perf_counter()-start)*1000))
        np.save(out/f"projection_{patch}.npy", matrices[patch])
    csv(out/"projection_setup.csv", setup)
    images = {}
    for sample in samples:
        with Image.open(sample.images[0]) as image:
            images[sample.stem] = np.asarray(image.convert("RGB"))
    timings, dimensions, patterns, all_maps = [], [], [], {}
    for longest, sizes in patches.items():
        for sample in samples:
            rgb = images[sample.stem]
            shared = preprocess(rgb, longest)
            h,w = shared[1].shape
            dimensions.append(dict(stem=sample.stem,longest=longest,original_width=sample.width,original_height=sample.height,width=w,height=h,nominal_scale=longest/max(sample.width,sample.height),scale_x=w/sample.width,scale_y=h/sample.height))
            for patch in sizes:
                maps = {}
                for method in METHODS:
                    maps[method] = score(shared,patch,method,matrices[patch],args.radius)
                    assert np.isfinite(maps[method]).all() and (maps[method]>=0).all()
                assert len({v.shape for v in maps.values()})==1
                all_maps[(sample.stem,longest,patch)] = maps
                np.savez_compressed(out/"scores"/f"{sample.stem}_{longest}_{patch}.npz", **maps)
                raw, projected = maps["raw"].ravel(), maps["projected"].ravel()
                patterns.append(dict(stem=sample.stem,longest=longest,patch=patch,pearson=float(np.corrcoef(raw,projected)[0,1]),relative_l2_error=float(np.linalg.norm(projected-raw)/max(np.linalg.norm(raw),1e-12))))
                # One full untimed warm-up per method, then rotated ordering across repeats.
                for method in METHODS:
                    score(preprocess(rgb,longest),patch,method,matrices[patch],args.radius)
                for repetition in range(args.repetitions):
                    for method in np.roll(METHODS,repetition):
                        start = time.perf_counter()
                        preprocessed = preprocess(rgb,longest)
                        split_time = time.perf_counter()
                        result = score(preprocessed,patch,method,matrices[patch],args.radius)
                        finish = time.perf_counter()
                        timings.append(dict(stem=sample.stem,longest=longest,patch=patch,method=str(method),repetition=repetition,patches=result.size,descriptor_dimension=1 if method=='gradient' else (patch*patch if method=='raw' else args.projection_dim),preprocess_ms=(split_time-start)*1000,scoring_ms=(finish-split_time)*1000,total_ms=(finish-start)*1000,ms_per_megapixel=(finish-start)*1000/(h*w/1e6)))
            print(f"Finished {sample.stem} at {longest}px",flush=True)
    csv(out/"dimensions.csv", dimensions)
    csv(out/"timings_repetitions.csv", timings)
    csv(out/"projection_patterns.csv", patterns)
    aggregate = []
    for longest, sizes in patches.items():
        for patch in sizes:
            group=[]
            for method in METHODS:
                rows=[r for r in timings if r['longest']==longest and r['patch']==patch and r['method']==method]
                row=dict(longest=longest,patch=patch,method=method,median_ms=float(np.median([r['total_ms'] for r in rows])),ms_per_megapixel=float(np.median([r['ms_per_megapixel'] for r in rows])),shared_preprocess_ms=float(np.median([r['preprocess_ms'] for r in rows])),scoring_ms=float(np.median([r['scoring_ms'] for r in rows])),patches_min=min(r['patches'] for r in rows),patches_max=max(r['patches'] for r in rows),descriptor_dimension=rows[0]['descriptor_dimension'])
                group.append(row)
            baseline=group[1]['median_ms']
            for row in group:
                row['relative_to_raw']=row['median_ms']/baseline
            aggregate.extend(group)
    csv(out/"timing_summary.csv",aggregate)
    scales=dict(gradient=float(np.percentile(np.concatenate([m['gradient'].ravel() for m in all_maps.values()]),99)),distance=float(np.percentile(np.concatenate([m[k].ravel() for m in all_maps.values() for k in ('raw','projected')]),99)))
    scales={k:max(v,1e-12) for k,v in scales.items()}
    config=dict(seed=42,validation_stems=selected,training_stems=sorted(training),patch_sizes=patches,stride_fraction=0.5,neighborhood_radius_grid_steps=args.radius,neighborhood_span_patch_sides=1+args.radius,projection_dimension=args.projection_dim,projection_distribution='Gaussian N(0,1/k)',distance_normalization='Euclidean norm divided by sqrt(original patch dimension)',boundary='Full patches only; truncated neighborhoods; query excluded; no padding; maps show stride-width cells centered on patches',display_limits=scales,display_policy='99th percentile pooled over fixed sample/configurations; visualization clipping only; saved scores unchanged',hardware=dict(platform=platform.platform(),processor=platform.processor(),cpu_count=os.cpu_count(),python=platform.python_version(),numpy=np.__version__,blas_threads=1),repetitions=args.repetitions,timing_policy='CPU wall time; warmup per image/config/method; median across images and repetitions; shared resize/grayscale/gradient included in every total; disk IO, matrix setup, plotting and reporting excluded',checks='Finite nonnegative scores; identical map shapes; query exclusion and projection reuse checked; geometry uses actual integer dimensions')
    if Path('/proc/cpuinfo').exists():
        config['hardware']['processor']=next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),platform.processor())
    config['hardware']['numpy_build']=np.__config__.show(mode='dicts')
    # Check query exclusion and an explicit small reference neighborhood.
    toy=np.arange(12,dtype=float).reshape(3,4,1)
    from .anomaly import surrounding_mean
    assert np.isclose(surrounding_mean(toy,1)[1,1,0],np.mean([0,1,2,4,6,8,9,10]))
    assert np.array_equal(matrices[32],projection_matrix(32,args.projection_dim))
    small_sample, polygon = min(((s,p) for s in samples for p in s.polygons),key=lambda sp:sp[1].area)
    config['zoom_stem']=small_sample.stem
    config['zoom_annotation_line']=polygon.line
    (out/"config.json").write_text(json.dumps(config,indent=2))
    for sample in samples:
        for longest,patch in ((640,32),(1280,64)):
            fig=comparison_figure(images[sample.stem],sample,longest,patch,all_maps[(sample.stem,longest,patch)],scales,args.radius)
            fig.savefig(out/"figures"/f"{sample.stem}_{longest}.png",dpi=140)
            plt.close(fig)
    width,height=preprocess(images[small_sample.stem],1280)[0].shape[1::-1]
    x0,y0,x1,y1=polygon.bounds
    cx,cy=(x0+x1)*width/2,(y0+y1)*height/2
    zoom=(max(0,cx-160),max(0,cy-110),min(width,cx+160),min(height,cy+110))
    for patch in patches[1280]:
        fig=comparison_figure(images[small_sample.stem],small_sample,1280,patch,all_maps[(small_sample.stem,1280,patch)],scales,args.radius,zoom=zoom)
        fig.savefig(out/"figures"/f"zoom_patch_{patch}.png",dpi=140)
        plt.close(fig)
    fig=patch_comparison_figure(small_sample,width,height,{p:all_maps[(small_sample.stem,1280,p)] for p in patches[1280]},scales,zoom)
    fig.savefig(out/'figures'/'zoom_patch_comparison.png',dpi=140)
    plt.close(fig)
    fig=timing_figure(aggregate)
    fig.savefig(out/"figures"/"timings.png",dpi=150)
    plt.close(fig)
    print(json.dumps(dict(output=str(out),images=selected,checks='passed'),indent=2))


if __name__ == '__main__':
    main()

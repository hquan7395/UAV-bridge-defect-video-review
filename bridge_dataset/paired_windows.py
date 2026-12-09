"""Experiment 3: paired annotated-positive and candidate-negative crop screening."""
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_key]='1'
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .data import load_dataset, write_csv, ensure_separate_output, CLASS_NAMES
from .anomaly import METHODS, preprocess, score, projection_matrix, overlay

ROOT=Path(__file__).resolve().parents[1]


def rectangle_sums(mask, x, y, width, height):
    integral=np.pad(mask.astype(np.int64).cumsum(0).cumsum(1),((1,0),(1,0)))
    return integral[y+height,x+width]-integral[y,x+width]-integral[y+height,x]+integral[y,x]


def buffered_mask(mask, radius):
    h,w=mask.shape
    y,x=np.indices((h,w))
    x0,y0=np.maximum(0,x-radius),np.maximum(0,y-radius)
    x1,y1=np.minimum(w,x+radius+1),np.minimum(h,y+radius+1)
    return rectangle_sums(mask,x0,y0,x1-x0,y1-y0)>0


def select_windows(sample, width, height, window=384, buffer=16, seed=42, step=16):
    """Selection uses annotation geometry only; score-blind and deterministic."""
    if min(width,height)<window:
        return None,'image_smaller_than_window'
    mask=Image.new('1',(width,height))
    draw=ImageDraw.Draw(mask)
    for polygon in sample.polygons:
        draw.polygon([(x*width,y*height) for x,y in polygon.vertices],fill=1)
    mask=np.asarray(mask,dtype=bool)
    expanded=buffered_mask(mask,buffer)
    xs=np.unique(np.r_[np.arange(0,width-window+1,step),width-window])
    ys=np.unique(np.r_[np.arange(0,height-window+1,step),height-window])
    xx,yy=np.meshgrid(xs,ys)
    x,y=xx.ravel(),yy.ravel()
    negative=np.flatnonzero(rectangle_sums(expanded,x,y,window,window)==0)
    if not len(negative):
        return None,'no_buffered_negative_window'
    target=np.full(len(x),-1,dtype=int)
    for index,polygon in enumerate(sample.polygons):
        a,b,c,d=polygon.bounds
        contained=(a*width>=x+buffer)&(b*height>=y+buffer)&(c*width<=x+window-buffer)&(d*height<=y+window-buffer)
        target[(target<0)&contained]=index
    positive=np.flatnonzero(target>=0)
    if not len(positive):
        return None,'no_fully_contained_defect_with_margin'
    stable_seed=int.from_bytes(hashlib.sha256(f'{seed}:{sample.stem}'.encode()).digest()[:8],'little')
    rng=np.random.default_rng(stable_seed)
    for pos in rng.permutation(positive):
        disjoint=(x[negative]+window<=x[pos])|(x[pos]+window<=x[negative])|(y[negative]+window<=y[pos])|(y[pos]+window<=y[negative])
        choices=negative[disjoint]
        if len(choices):
            neg=int(rng.choice(choices))
            boxes={kind:[int(x[i]),int(y[i]),int(x[i]+window),int(y[i]+window)] for kind,i in [('positive',pos),('negative',neg)]}
            assert rectangle_sums(expanded,np.array(x[neg]),np.array(y[neg]),window,window)==0
            polygon=sample.polygons[target[pos]]
            return dict(boxes=boxes,target_line=polygon.line,target_class=CLASS_NAMES[polygon.class_id],positive_annotation_fraction=float(rectangle_sums(mask,np.array(x[pos]),np.array(y[pos]),window,window)/window**2)),''
    return None,'no_nonoverlapping_pair'


def crop_preprocess(crop):
    """All gradient and neighborhood operations stay inside this crop."""
    return preprocess(crop,max(crop.shape[:2]))


def window_score(values, fraction=0.05):
    flat=values.ravel()
    count=max(1,math.ceil(len(flat)*fraction))
    return float(np.partition(flat,-count)[-count:].mean())


def paired_metrics(positive,negative,threshold):
    positive,negative=np.asarray(positive),np.asarray(negative)
    recalled=(positive>=threshold).astype(float)
    alarms=(negative>=threshold).astype(float)
    ranks=(positive>negative).astype(float)+0.5*(positive==negative)
    auc=float(np.mean((positive[:,None]>negative).astype(float)+0.5*(positive[:,None]==negative)))
    rng=np.random.default_rng(42)
    indices=rng.integers(0,len(positive),(1000,len(positive)))
    result=dict(pairs=len(positive),recall=float(recalled.mean()),candidate_negative_fpr=float(alarms.mean()),paired_ranking=float(ranks.mean()),auc=auc)
    for name,values in [('recall',recalled),('candidate_negative_fpr',alarms),('paired_ranking',ranks)]:
        lower,upper=np.quantile(values[indices].mean(1),[.025,.975])
        result[name+'_ci_low']=float(lower);result[name+'_ci_high']=float(upper)
    return result


def save_csv(path,rows):
    write_csv(path,rows,list(rows[0]))


def summary_figure(metrics):
    fig,axes=plt.subplots(1,3,figsize=(18,4.5),layout='constrained')
    selected=[r for r in metrics if r['split']=='val']
    names=[f"{r['method']}\np{r['patch']}" for r in selected]
    for ax,key,title in zip(axes,['recall','candidate_negative_fpr','paired_ranking'],['Positive-window recall','Candidate-negative false alarms','Positive > paired negative']):
        ax.bar(np.arange(len(selected)),[float(r[key]) for r in selected],color=['#377eb8','#ff7f00','#4daf4a']*3)
        ax.set(xticks=np.arange(len(selected)),xticklabels=names,ylim=(0,1),title=title)
        ax.tick_params(axis='x',labelsize=7)
        ax.axhline(.5,color='gray',ls='--',lw=.7)
    return fig


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'reports'/'paired_windows')
    parser.add_argument('--window',type=int,default=384)
    args=parser.parse_args()
    if args.window<160:
        parser.error('Window must be at least 160 pixels for the fixed patch sizes.')
    out=args.output.resolve();source=ROOT/'data'/'01_curated_dataset_images_annotations'
    ensure_separate_output(out,source)
    if out.exists(): raise FileExistsError(f'Output exists: {out}')
    out.mkdir(parents=True)
    for name in ['figures','crops','maps']:(out/name).mkdir()
    dataset=load_dataset(source)
    if dataset.errors: raise ValueError('Source has loading errors.')
    manifest=json.loads((ROOT/'data'/'bridge_yolo'/'split_manifest.json').read_text())
    records={r['stem']:r for r in manifest['samples']}
    train_hashes={r['image_sha256'] for r in records.values() if r['split']=='train'}
    seen={'train':set(),'val':set()}
    projections={p:projection_matrix(p) for p in [32,64,128]}
    selections=[];scores=[]
    for index,sample in enumerate(dataset.samples):
        if sample.stem not in records: continue
        record=records[sample.stem]
        with Image.open(sample.images[0]) as image: rgb=np.asarray(image.convert('RGB'))
        # Resize full image once. Compute gradients afresh within each selected crop below.
        resized=preprocess(rgb,1280)[0]
        h,w=resized.shape[:2]
        pair,reason=select_windows(sample,w,h,args.window)
        row=dict(stem=sample.stem,split=record['split'],image_sha256=record['image_sha256'],source_image=sample.images[0],original_width=sample.width,original_height=sample.height,width=w,height=h,scale_x=w/sample.width,scale_y=h/sample.height,eligible=pair is not None,reason=reason,analysis_status='ineligible',pair=pair)
        if pair:
            digest=record['image_sha256'];split=record['split']
            if split=='val' and digest in train_hashes: row['analysis_status']='cross_split_duplicate'
            elif digest in seen[split]: row['analysis_status']='within_split_duplicate'
            else:
                row['analysis_status']='included';seen[split].add(digest)
            # Retain selected geometry for every eligible image; score only independent representatives.
            if row['analysis_status']=='included':
                for kind,box in pair['boxes'].items():
                    x0,y0,x1,y1=box
                    crop=resized[y0:y1,x0:x1].copy()
                    Image.fromarray(crop).save(out/'crops'/f'{sample.stem}_{kind}.png')
                    pre=crop_preprocess(crop)
                    for patch,projection in projections.items():
                        maps={method:score(pre,patch,method,projection,radius=2) for method in METHODS}
                        np.savez_compressed(out/'maps'/f'{sample.stem}_{kind}_{patch}.npz',**maps)
                        for method,values in maps.items():
                            assert np.isfinite(values).all() and (values>=0).all()
                            scores.append(dict(stem=sample.stem,split=split,kind=kind,patch=patch,method=method,score=window_score(values),patch_count=values.size))
        selections.append(row)
        if (index+1)%50==0: print(f'Processed {index+1}/{len(dataset.samples)} images',flush=True)
    (out/'window_manifest.json').write_text(json.dumps(selections,indent=2))
    selection_csv=[]
    for row in selections:
        pair=row['pair'] or {}
        selection_csv.append({k:v for k,v in row.items() if k!='pair'}|dict(positive_box=json.dumps(pair.get('boxes',{}).get('positive')),negative_box=json.dumps(pair.get('boxes',{}).get('negative')),target_class=pair.get('target_class',''),target_line=pair.get('target_line','')))
    save_csv(out/'window_manifest.csv',selection_csv)
    save_csv(out/'window_scores.csv',scores)
    metrics=[];thresholds=[]
    for patch in projections:
        for method in METHODS:
            group=[r for r in scores if r['patch']==patch and r['method']==method]
            positive=sorted(r['score'] for r in group if r['split']=='train' and r['kind']=='positive')
            if not positive:raise ValueError('No training positives.')
            threshold=float(np.quantile(positive,.1,method='lower'))
            thresholds.append(dict(patch=patch,method=method,threshold=threshold,rule='Training-positive 10th percentile (lower); predict positive if score >= threshold'))
            for split in ['train','val']:
                pos={r['stem']:r['score'] for r in group if r['split']==split and r['kind']=='positive'}
                neg={r['stem']:r['score'] for r in group if r['split']==split and r['kind']=='negative'}
                assert pos.keys()==neg.keys() and len(pos)>0
                ordered=sorted(pos)
                metrics.append(dict(patch=patch,method=method,split=split,threshold=threshold,**paired_metrics([pos[s] for s in ordered],[neg[s] for s in ordered],threshold)))
    save_csv(out/'metrics.csv',metrics);save_csv(out/'thresholds.csv',thresholds)
    training_metrics=[r for r in metrics if r['split']=='train']
    chosen=min(training_metrics,key=lambda r:(r['candidate_negative_fpr'],-r['paired_ranking'],r['patch'],r['method']))
    included=[r for r in selections if r['analysis_status']=='included']
    assert not {r['image_sha256'] for r in included if r['split']=='train'} & {r['image_sha256'] for r in included if r['split']=='val'}
    counts={split:{status:sum(r['split']==split and r['analysis_status']==status for r in selections) for status in ['included','ineligible','cross_split_duplicate','within_split_duplicate']} for split in ['train','val']}
    config=dict(longest=1280,window=args.window,buffer=16,selection_grid_step=16,seed=42,patch_sizes=[32,64,128],stride_fraction=.5,neighborhood_radius=2,projection_dimension=64,aggregation='Mean of largest ceil(5% * patch_count) scores',target_training_recall=.9,counts=counts,selected_by_training=dict(method=chosen['method'],patch=chosen['patch'],threshold=chosen['threshold']),candidate_negative_status='Outside buffered annotations; not verified defect-free',duplicate_policy='Keep first eligible representative per exact image hash per split; exclude every validation hash present anywhere in original training split',pair_selection='Reproducible shuffled positive grid positions; require full annotated polygon with 16px inset; uniformly choose disjoint negative position outside all buffered polygons; no score-based selection')
    (out/'config.json').write_text(json.dumps(config,indent=2))
    fig=summary_figure(metrics);fig.savefig(out/'figures'/'validation_metrics.png',dpi=150);plt.close(fig)
    validation=sorted([r for r in included if r['split']=='val'],key=lambda r:r['stem'])
    rng=np.random.default_rng(42)
    displayed=[validation[i] for i in sorted(rng.choice(len(validation),min(6,len(validation)),replace=False))]
    (out/'gallery_stems.json').write_text(json.dumps([r['stem'] for r in displayed]))
    fig,axes=plt.subplots(len(displayed),2,figsize=(9,4*len(displayed)),squeeze=False,layout='constrained')
    lookup={s.stem:s for s in dataset.samples}
    for axrow,row in zip(axes,displayed):
        for ax,kind in zip(axrow,['positive','negative']):
            box=row['pair']['boxes'][kind]
            with Image.open(out/'crops'/f"{row['stem']}_{kind}.png") as image: ax.imshow(image,extent=(box[0],box[2],box[3],box[1]))
            overlay(ax,lookup[row['stem']],row['width'],row['height'],False)
            ax.set(xlim=(box[0],box[2]),ylim=(box[3],box[1]),title=f"{row['stem']} | {kind}",xlabel='Resized image x (px)',ylabel='Resized image y (px)')
    fig.savefig(out/'figures'/'paired_gallery.png',dpi=130);plt.close(fig)
    for page,start in enumerate(range(0,len(validation),12),1):
        batch=validation[start:start+12]
        fig,axes=plt.subplots(3,4,figsize=(12,9),layout='constrained')
        for ax in axes.flat:ax.axis('off')
        for ax,row in zip(axes.flat,batch):
            with Image.open(out/'crops'/f"{row['stem']}_negative.png") as image:ax.imshow(image)
            ax.set_title(row['stem'],fontsize=9)
        fig.suptitle('Candidate-negative validation crops: visual review, not confirmed negatives')
        fig.savefig(out/'figures'/f'negative_review_{page}.png',dpi=120);plt.close(fig)
    print(json.dumps(config,indent=2),flush=True)


if __name__=='__main__':main()

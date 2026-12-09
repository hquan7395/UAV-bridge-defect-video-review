import json, os, sys, collections, numpy as np
from pathlib import Path

from PIL import Image
R=os.environ.get('BRIDGE_ROOT',str(Path(__file__).resolve().parents[4]))
D=os.environ.get('BRIDGE_DATASET',R+'/data/bridge_yolo_detect_balanced')
SIZE=int(os.environ.get('BRIDGE_INFERENCE_SIZE','960'))
P=R+'/reports/training/uav_yolo11n_balanced_1280_weighted_resampled/worst_predictions/predictions.json'
N=['Crack','ACrack','Efflorescence','WConccor','Spalling','Wetspot','Rust','ExposedRebars']
stems=[os.path.splitext(os.path.basename(l.strip()))[0] for l in open(D+'/test.txt') if l.strip()]
imgdir=D+'/images/test'; files={os.path.splitext(f)[0]:f for f in os.listdir(imgdir)}
gt={};sz={}
for s in stems:
    with Image.open(os.path.join(imgdir,files[s])) as im:
        w,h=im.size
        if im.getexif().get(274) in (5,6,7,8):
            w,h=h,w
    sz[s]=(w,h)
    g=[]
    for line in open(f'{D}/labels/test/{s}.txt'):
        p=line.split()
        if not p: continue
        c=int(p[0]);x,y,bw,bh=map(float,p[1:5])
        g.append((c,(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h))
    gt[s]=g
P=sys.argv[2] if len(sys.argv)>2 else P
pr=json.load(open(P)); OFF=int(sys.argv[1]) if len(sys.argv)>1 else 1
preds=collections.defaultdict(list)
for d in pr:
    cls=d['category_id']-OFF
    if d['image_id'] not in gt or not 0 <= cls < len(N):
        raise ValueError(f"Prediction image ID or class is outside the dataset: {d}")
    x,y,w,h=d['bbox']; preds[d['image_id']].append((cls,x,y,x+w,y+h,d['score']))
def iou(a,b):
    ix=max(0,min(a[2],b[2])-max(a[0],b[0]));iy=max(0,min(a[3],b[3])-max(a[1],b[1]))
    i=ix*iy;u=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i;return i/u if u>0 else 0
def background_per_image(conf=.50, ims=stems):
    return np.array([
        sum(p[5]>=conf and all(iou(p[1:5],g[1:5])<.10 for g in gt[s]) for p in preds[s])
        for s in ims
    ])

def bootstrap_totals(values, draws=10000):
    values=np.asarray(values)
    indices=np.random.default_rng(45).integers(0,len(values),size=(draws,len(values)))
    return values[indices].sum(axis=1)

def ap(thr,agn=False,cls=None):
    # VOC/COCO-style greedy matching, 101-pt
    recs=[];npos=0
    for s in stems:
        g=[x for x in gt[s] if agn or x[0]==cls]; npos+=len(g); used=[False]*len(g)
        pp=sorted([p for p in preds[s] if agn or p[0]==cls],key=lambda p:-p[5])
        for p in pp:
            best=-1;bi=-1
            for j,q in enumerate(g):
                if used[j]: continue
                v=iou(p[1:5],q[1:5])
                if v>best: best,bi=v,j
            if best>=thr: used[bi]=True; recs.append((p[5],1))
            else: recs.append((p[5],0))
    if npos==0: return float('nan')
    recs.sort(key=lambda r:-r[0]); tp=np.cumsum([r[1] for r in recs]); fp=np.cumsum([1-r[1] for r in recs])
    rc=tp/npos; prc=tp/np.maximum(tp+fp,1e-9)
    for i in range(len(prc)-2,-1,-1): prc[i]=max(prc[i],prc[i+1])
    return np.mean([prc[np.searchsorted(rc,t,side='left')] if np.searchsorted(rc,t,side='left')<len(prc) else 0 for t in np.linspace(0,1,101)])
out={}
print('mapping offset',OFF,'images',len(stems),'gt',sum(len(v) for v in gt.values()),'preds',len(pr))
print('\n== AP by IoU threshold: class-aware mean over classes / class-agnostic')
for t in [0.1,0.3,0.5,0.75]:
    ca=np.nanmean([ap(t,cls=c) for c in range(8)]); ag=ap(t,agn=True)
    print(f'IoU{t}: class-aware mAP {ca*100:.1f}  agnostic AP {ag*100:.1f}')
print('\n== per-class AP50 / AP@0.1 / AP75')
for c in range(8): print(f'{N[c]:14s} AP10 {ap(.1,cls=c)*100:5.1f} AP30 {ap(.3,cls=c)*100:5.1f} AP50 {ap(.5,cls=c)*100:5.1f} AP75 {ap(.75,cls=c)*100:5.1f}')
for CONF in [0.25,0.01]:
  cat=collections.Counter();pc=collections.defaultdict(collections.Counter);conf=collections.Counter()
  for s in stems:
    pp=[p for p in preds[s] if p[5]>=CONF]
    for g in gt[s]:
        same=max([iou(p[1:5],g[1:5]) for p in pp if p[0]==g[0]],default=0)
        oth=[(iou(p[1:5],g[1:5]),p[0]) for p in pp if p[0]!=g[0]]; om=max(oth,default=(0,-1))
        if same>=.5: k='TP'
        elif same>=.1: k='localization (right class, IoU .1-.5)'
        elif om[0]>=.5: k='class confusion (IoU>=.5, wrong class)'; conf[(N[g[0]],N[om[1]])]+=1
        elif om[0]>=.1: k='wrong class + poor box'; conf[(N[g[0]],N[om[1]])]+=1
        else: k='missed (no pred IoU>=.1)'
        cat[k]+=1; pc[N[g[0]]][k]+=1
  print(f'\n== GT outcome at conf>={CONF}'); tot=sum(cat.values())
  for k,v in cat.most_common(): print(f'  {k:42s} {v:4d} {v/tot*100:5.1f}%')
  ks=['TP','localization (right class, IoU .1-.5)','class confusion (IoU>=.5, wrong class)','wrong class + poor box','missed (no pred IoU>=.1)']
  print('  per class [TP, loc, cls, cls+loc, missed]:')
  for n in N: print(f'   {n:14s}',[pc[n][k] for k in ks])
  print('  top confusions (GT -> pred):',conf.most_common(10))
# FP breakdown conf>=.25
fc=collections.Counter(); fpc=collections.defaultdict(collections.Counter); bgfp=[]
for s in stems:
    used=set()
    for p in sorted([p for p in preds[s] if p[5]>=.25],key=lambda p:-p[5]):
        ious=[(iou(p[1:5],g[1:5]),j,g[0]) for j,g in enumerate(gt[s])]
        same=[x for x in ious if x[2]==p[0]]; bs=max(same,default=(0,-1,-1)); ba=max(ious,default=(0,-1,-1))
        free=max((x for x in same if x[1] not in used),default=(0,-1,-1))
        if free[0]>=.5: used.add(free[1]); continue
        if bs[0]>=.5: k='duplicate'
        elif bs[0]>=.1: k='localization'
        elif ba[0]>=.1: k='wrong class'
        else: k='background (no GT IoU>=.1)'; bgfp.append((p[5],s,N[p[0]]))
        fc[k]+=1; fpc[N[p[0]]][k]+=1
print('\n== FP outcome at conf>=0.25',dict(fc))
for n in N: print('  ',n,dict(fpc[n]))
bgfp.sort(reverse=True); print('  highest-confidence background FPs:',[(round(a,2),b,c) for a,b,c in bgfp[:15]])
print('  background FPs with conf>=0.5:',sum(1 for x in bgfp if x[0]>=.5))
print('\n== Annotated-background predictions and 95% image bootstrap CIs')
for cutoff in (.25,.50):
    values=background_per_image(cutoff)
    lo,hi=np.quantile(bootstrap_totals(values),[.025,.975])
    print(f'  confidence >= {cutoff:.2f}  {values.sum()}  95% CI [{lo:.0f}, {hi:.0f}]')
# size: missed rate by GT box size (box area at 960 long side)
print(f'\n== recall (conf>=0.01, IoU>=.5 same class) by GT short side at {SIZE} px')
bins=[0,8,16,32,64,1e9];rc=collections.defaultdict(lambda:[0,0])
for s in stems:
    w,h=sz[s];k=SIZE/max(w,h);pp=[p for p in preds[s] if p[5]>=.01]
    for g in gt[s]:
        ss=min(g[3]-g[1],g[4]-g[2])*k; b=next(i for i in range(5) if ss<bins[i+1])
        hit=any(p[0]==g[0] and iou(p[1:5],g[1:5])>=.5 for p in pp)
        rc[(N[g[0]],b)][0]+=hit; rc[(N[g[0]],b)][1]+=1; rc[('ALL',b)][0]+=hit; rc[('ALL',b)][1]+=1
lab=['<8','8-16','16-32','32-64','>=64']
for n in N+['ALL']: print(f'  {n:14s}',' '.join(f'{lab[b]}:{rc[(n,b)][0]}/{rc[(n,b)][1]}' for b in range(5)))
print('\nimage sizes',collections.Counter(sz.values()).most_common())

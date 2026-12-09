import sys,os,csv,collections,numpy as np
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'tide.py')).read().split("out={}")[0]
_a=sys.argv[1:]; sys.argv=['x','1']+_a; exec(src)
rows=list(csv.DictReader(open(D+'/split_manifest.csv'))); sha={r['stem']:r['image_sha256'] for r in rows if r['split']=='test'}
seen=set(); U=[]
for s in sorted(stems):
    if sha[s] not in seen: seen.add(sha[s]); U.append(s)
def inter(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def area(a): return (a[2]-a[0])*(a[3]-a[1])
def hit(p,g,mode):
    if mode=='iou10': return iou(p,g)>=.1
    if mode=='iou30': return iou(p,g)>=.3
    if mode=='cover': i=inter(p,g); return iou(p,g)>=.1 or i>=.5*area(g) or i>=.5*area(p)
def per_image_counts(conf,mode,cls=None,agn=False,ims=U):
    rows=[]
    for s in ims:
        P=[p for p in preds[s] if p[5]>=conf and (cls is None or p[0]==cls)]
        G=[g for g in gt[s] if cls is None or g[0]==cls]
        if mode.startswith('iou'):  # one-to-one greedy
            used=set()
            for p in sorted(P,key=lambda p:-p[5]):
                c=[(iou(p[1:5],g[1:5]),j) for j,g in enumerate(G) if j not in used and (agn or g[0]==p[0]) and hit(p[1:5],g[1:5],mode)]
                if c: used.add(max(c)[1])
            rows.append((len(used),len(P),len(used),len(G)))
        else:  # many-to-many coverage
            gh=[any((agn or p[0]==g[0]) and hit(p[1:5],g[1:5],mode) for p in P) for g in G]
            ph=[any((agn or p[0]==g[0]) and hit(p[1:5],g[1:5],mode) for g in G) for p in P]
            rows.append((ph.count(True),len(P),gh.count(True),len(G)))
    return np.asarray(rows)

def prf_from_totals(totals):
    tp_pred,n_pred,tp_gt,n_gt=np.moveaxis(totals,-1,0)
    pr=tp_pred/np.maximum(n_pred,1)
    r=tp_gt/np.maximum(n_gt,1)
    return np.stack((pr,r,2*pr*r/np.maximum(pr+r,1e-9)),axis=-1)

def prf(conf,mode,cls=None,agn=False,ims=U):
    return prf_from_totals(per_image_counts(conf,mode,cls,agn,ims).sum(axis=0))

print(f'{len(U)} unique test images, inference size {SIZE}')
for mode in ['iou10','iou30','cover']:
    for agn in [False,True]:
        best=max(((prf(c,mode,agn=agn),c) for c in np.arange(.05,.8,.05)),key=lambda t:t[0][2])
        a=prf(.25,mode,agn=agn)
        print(f'{mode:6s} {"class-agnostic" if agn else "class-aware   "} @0.25 P {a[0]*100:5.1f} R {a[1]*100:5.1f} F1 {a[2]*100:5.1f} | best F1 {best[0][2]*100:5.1f} at conf {best[1]:.2f} (P {best[0][0]*100:.1f} R {best[0][1]*100:.1f})')
print('\n== Class-aware loose metrics at confidence 0.25 with 95% image bootstrap CIs')
for mode in ['iou10','iou30','cover']:
    values=per_image_counts(.25,mode)
    point=prf_from_totals(values.sum(axis=0))
    low,high=np.quantile(prf_from_totals(bootstrap_totals(values)),[.025,.975],axis=0)
    detail=" · ".join(f"{metric} {p:.2%} [{a:.2%}, {b:.2%}]" for metric,p,a,b in zip(("P","R","F1"),point,low,high))
    print(f'  {mode}  {detail}')
bg=background_per_image(.50,ims=U)
low,high=np.quantile(bootstrap_totals(bg),[.025,.975])
print(f'  Background predictions at confidence >= .50  {bg.sum()}  95% CI [{low:.0f}, {high:.0f}]')
print('\nper class @ best-F1 conf, class-aware  [IoU>=0.5 | IoU>=0.1 | coverage]')
for c in range(8):
    out=[]
    for mode in ['iou50','iou10','cover']:
        m='iou10' if mode=='iou50' else mode
        if mode=='iou50':
            def h50(p,g,_m): return iou(p,g)>=.5
        res=[]
        for cf in np.arange(.05,.8,.05):
            if mode=='iou50':
                old=globals()['hit']; globals()['hit']=lambda p,g,mm: iou(p,g)>=.5; r=prf(cf,'iou10',cls=c); globals()['hit']=old
            else: r=prf(cf,m,cls=c)
            res.append((r,cf))
        b=max(res,key=lambda t:t[0][2]); out.append(f'P{b[0][0]*100:3.0f} R{b[0][1]*100:3.0f} F1{b[0][2]*100:3.0f}@{b[1]:.2f}')
    print(f'  {N[c]:14s}',' | '.join(out))

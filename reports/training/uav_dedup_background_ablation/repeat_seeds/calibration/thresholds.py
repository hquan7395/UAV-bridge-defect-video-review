import argparse
import collections
import json
import random
from pathlib import Path

from cmp_models import N, S, iou, load, load_test_annotations

parser = argparse.ArgumentParser(description='Recompute the seed-45 calibration comparison.')
parser.add_argument('--output', type=Path, default=Path(__file__).with_name('threshold_analysis.json'))
args = parser.parse_args()
stems, _, gt = load_test_annotations()
NMS='0.70'
M={'Simple':load(f'{S}/control/unweighted/test_nms_{NMS}/predictions.json'),'Complex':load(f'{S}/backgrounds/weighted_resampled/test_nms_{NMS}/predictions.json')}
def inter(a,b): return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def ar(a): return (a[2]-a[0])*(a[3]-a[1])
def cover(b,g): i=inter(b,g); return iou(b,g)>=.1 or i>=.5*ar(g) or i>=.5*ar(b)
T=[round(0.05*i,2) for i in range(1,17)]
BIG=['Crack','Efflorescence','Wetspot','Rust','Spalling']; RARE=['ACrack','WConccor','ExposedRebars']
# C[model][match][img][cls][ti] = (tp_pred, n_pred, tp_gt, n_gt)
C={}
for mn,P in M.items():
    C[mn]={}
    for match in ['coverage','iou50']:
        C[mn][match]={}
        for s in stems:
            C[mn][match][s]={}
            for k in N:
                G=[g for g in gt[s] if N[g[0]]==k]; row=[]
                for t in T:
                    pp=sorted([p for p in P[s] if p[0]==k and p[2]>=t],key=lambda p:-p[2])
                    if match=='coverage':
                        tpp=sum(1 for c,b,sc in pp if any(cover(b,g[1:]) for g in G)); tpg=sum(1 for g in G if any(cover(b,g[1:]) for c,b,sc in pp))
                    else:
                        used=set();tpp=0
                        for c,b,sc in pp:
                            best=-1;bj=-1
                            for j,g in enumerate(G):
                                if j in used: continue
                                v=iou(b,g[1:])
                                if v>best: best,bj=v,j
                            if best>=.5: used.add(bj); tpp+=1
                        tpg=tpp
                    row.append((tpp,len(pp),tpg,len(G)))
                C[mn][match][s][k]=row
def agg(mn,match,ims,classes,ti):
    a=[0,0,0,0]
    for s in ims:
        for k in classes:
            x=C[mn][match][s][k][ti]
            for i in range(4): a[i]+=x[i]
    return a
def prf(a):
    p=a[0]/a[1] if a[1] else 0; r=a[2]/a[3] if a[3] else 0; return p,r,(2*p*r/(p+r) if p+r else 0)
def choose(mn,match,ims,classes,rule):
    vals=[prf(agg(mn,match,ims,classes,ti)) for ti in range(len(T))]
    if rule=='f1': return max(range(len(T)),key=lambda i:(vals[i][2],-i))
    # precision target: lowest threshold reaching target, else highest-precision threshold
    ok=[i for i in range(len(T)) if vals[i][0]>=rule and agg(mn,match,ims,classes,i)[1]>0]
    return ok[0] if ok else max(range(len(T)),key=lambda i:vals[i][0])
def schemes(mn,match,ims,rule):
    g=choose(mn,match,ims,N,rule)
    pc_pool={k:choose(mn,match,ims,[k],rule) for k in BIG}; r=choose(mn,match,ims,RARE,rule); pc_pool.update({k:r for k in RARE})
    pc_all={k:choose(mn,match,ims,[k],rule) for k in N}
    return {'Global':{k:g for k in N},'Per-class (rare pooled)':pc_pool,'Per-class (all own)':pc_all}
def evaluate(mn,match,ims,th):
    per={k:agg(mn,match,ims,[k],th[k]) for k in N}; tot=[sum(per[k][i] for k in N) for i in range(4)]
    p,r,f=prf(tot); macro=sum(prf(per[k])[2] for k in N)/len(N)
    return dict(P=p,R=r,F1=f,macroF1=macro,n_pred=tot[1],per={k:prf(per[k])+(per[k][1],) for k in N})
res={}; random.seed(7); REPS=20
for mn in M:
  for match in ['coverage','iou50']:
    for rule in ['f1',0.85]:
        key=f'{mn}|{match}|{rule}'; acc=collections.defaultdict(list); chosen=collections.defaultdict(list)
        for rep in range(REPS):
            ims=stems[:]; random.shuffle(ims); folds=[ims[i::5] for i in range(5)]
            sums=collections.defaultdict(lambda: collections.defaultdict(lambda:[0,0,0,0]))
            for f in range(5):
                test=folds[f]; train=[s for j in range(5) if j!=f for s in folds[j]]
                for sch,th in schemes(mn,match,train,rule).items():
                    for k in N:
                        chosen[(sch,k)].append(T[th[k]]); a=agg(mn,match,test,[k],th[k])
                        for i in range(4): sums[sch][k][i]+=a[i]
            for sch in sums:
                tot=[sum(sums[sch][k][i] for k in N) for i in range(4)]; p,r,f1=prf(tot)
                acc[(sch,'P')].append(p); acc[(sch,'R')].append(r); acc[(sch,'F1')].append(f1)
                acc[(sch,'macroF1')].append(sum(prf(sums[sch][k])[2] for k in N)/len(N))
                for k in N:
                    pk,rk,fk=prf(sums[sch][k]); acc[(sch,k,'P')].append(pk); acc[(sch,k,'R')].append(rk); acc[(sch,k,'F1')].append(fk)
        full=schemes(mn,match,stems,rule)
        res[key]={'cv':{('|'.join(k)):[sum(v)/len(v),(sum((x-sum(v)/len(v))**2 for x in v)/len(v))**.5] for k,v in acc.items()},
                  'chosen_sd':{('|'.join(k)):[sum(v)/len(v),(sum((x-sum(v)/len(v))**2 for x in v)/len(v))**.5] for k,v in chosen.items()},
                  'fit_all':{sch:{'thresholds':{k:T[th[k]] for k in N},'insample':evaluate(mn,match,stems,th)} for sch,th in full.items()}}
grid={}
for mn in M:
    for match in ['coverage','iou50']:
        for k in N+['ALL']:
            cls=N if k=='ALL' else [k]
            grid[f'{mn}|{match}|{k}']=[(T[i],)+prf(agg(mn,match,stems,cls,i))+(agg(mn,match,stems,cls,i)[1],agg(mn,match,stems,cls,i)[3]) for i in range(len(T))]
args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open('w', encoding='utf-8') as stream:
    json.dump({'meta':dict(seed=45,nms=NMS,images=len(stems),boxes=sum(len(gt[s]) for s in stems),reps=REPS,folds=5,thresholds=T,big=BIG,rare=RARE,
       boxes_per_class={k:sum(1 for s in stems for g in gt[s] if N[g[0]]==k) for k in N}),'grid':grid,'res':res},stream)
for key,v in res.items():
    print('\n'+key)
    for sch in ['Global','Per-class (rare pooled)','Per-class (all own)']:
        cv=v['cv']; print(f"  {sch:26s} CV P {cv[sch+'|P'][0]*100:5.1f} R {cv[sch+'|R'][0]*100:5.1f} F1 {cv[sch+'|F1'][0]*100:5.1f}±{cv[sch+'|F1'][1]*100:.1f} macroF1 {cv[sch+'|macroF1'][0]*100:5.1f}±{cv[sch+'|macroF1'][1]*100:.1f} | fit-all th {v['fit_all'][sch]['thresholds']}")

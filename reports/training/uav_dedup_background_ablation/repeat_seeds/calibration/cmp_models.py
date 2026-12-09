import json,os,csv,collections
from pathlib import Path

from PIL import Image,ImageDraw
ROOT = Path(__file__).resolve().parents[5]
D = ROOT / 'data/bridge_yolo_detect_dedup'
STUDY = Path(__file__).resolve().parents[1]
S = STUDY / 'seed_45'
O = STUDY / 'fp_review'
N=['Crack','ACrack','Efflorescence','WConccor','Spalling','Wetspot','Rust','ExposedRebars']


def load_test_annotations():
    stems = [Path(line.strip()).stem for line in
             (D / 'test.txt').read_text(encoding='utf-8').splitlines() if line.strip()]
    files = {path.stem: path for path in (D / 'images/test').iterdir()}
    annotations = {}
    for stem in stems:
        with Image.open(files[stem]) as image:
            width, height = image.size
        boxes = []
        for line in (D / 'labels/test' / f'{stem}.txt').read_text(encoding='utf-8').splitlines():
            fields = line.split()
            if fields:
                class_id = int(fields[0])
                x, y, box_width, box_height = map(float, fields[1:5])
                boxes.append((class_id,
                              (x - box_width / 2) * width, (y - box_height / 2) * height,
                              (x + box_width / 2) * width, (y + box_height / 2) * height))
        annotations[stem] = boxes
    return stems, files, annotations


def iou(a,b):
    ix=max(0,min(a[2],b[2])-max(a[0],b[0]));iy=max(0,min(a[3],b[3])-max(a[1],b[1]));i=ix*iy
    u=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i; return i/u if u>0 else 0
def load(p):
    out=collections.defaultdict(list)
    with Path(p).open(encoding='utf-8') as stream:
        predictions = json.load(stream)
    for d in predictions:
        x,y,w,h=d['bbox']; out[d['image_id']].append((N[d['category_id']-1],(x,y,x+w,y+h),d['score']))
    return out


def main():
    stems, files, gt = load_test_annotations()
    M={'simple':load(f'{S}/control/unweighted/test_nms_0.60/predictions.json'),'complex':load(f'{S}/backgrounds/weighted_resampled/test_nms_0.60/predictions.json')}
    def bgpreds(P,th):
        return [(s,c,b,sc) for s in stems for c,b,sc in P[s] if sc>=th and max([iou(b,g[1:]) for g in gt[s]],default=0)<.1]
    regs=json.load(open(O / 'regions.json', encoding='utf-8')); rev={r['id']:r for r in csv.DictReader(open(O / 'review_F001_F048.csv', encoding='utf-8'))}
    def best(P,r):
        c=[(sc,cl) for cl,b,sc in P[r['img']] if iou(b,r['box'])>=.3]; return max(c) if c else (0,'')
    tab=collections.defaultdict(lambda: collections.Counter())
    rows=[]
    for r in regs[:48]:
        v=rev[r['id']]['claude_verdict']; bs=best(M['simple'],r); bc=best(M['complex'],r)
        for name,b in [('simple',bs),('complex',bc)]:
            tab[(name,v)]['>=0.5']+= b[0]>=.5; tab[(name,v)]['>=0.25']+= b[0]>=.25
        rows.append((r['id'],v,rev[r['id']]['claude_note'],bs,bc))
    for v in ['likely true false positive','ambiguous','likely missing label']:
        n=sum(1 for x in rows if x[1]==v)
        print(f'{v:28s} n={n:2d} | simple >=0.5 {tab[("simple",v)][">=0.5"]:2d} >=0.25 {tab[("simple",v)][">=0.25"]:2d} | complex >=0.5 {tab[("complex",v)][">=0.5"]:2d} >=0.25 {tab[("complex",v)][">=0.25"]:2d}')
    print('\nreal FP regions, best score simple vs complex:')
    for x in rows:
        if x[1]=='likely true false positive': print(f'  {x[0]} {x[2]:28s} simple {x[3][0]:.2f} {x[3][1]:13s} complex {x[4][0]:.2f} {x[4][1]}')
    for th in [.5,.25]:
        a=bgpreds(M['simple'],th); b=bgpreds(M['complex'],th)
        print(f'\nall background preds >= {th}: simple {len(a)}, complex {len(b)}; by class simple',dict(collections.Counter(x[1] for x in a)),'complex',dict(collections.Counter(x[1] for x in b)))
    # unique confident bg boxes per model (not matched by other model at >=0.25)
    def uniq(A,Bp):
        return [x for x in A if not any(iou(x[2],b)>=.3 and sc>=.25 for c,b,sc in Bp[x[0]])]
    us=uniq(bgpreds(M['simple'],.5),M['complex']); uc=uniq(bgpreds(M['complex'],.5),M['simple'])
    print('\nconfident bg boxes only in simple:',len(us),' only in complex:',len(uc))
    json.dump({'only_simple':[(s,c,[round(v) for v in b],round(sc,2)) for s,c,b,sc in us],'only_complex':[(s,c,[round(v) for v in b],round(sc,2)) for s,c,b,sc in uc]},open(O / 'unique_background_boxes.json','w',encoding='utf-8'))
    # sheet: rows = unique-to-model confident boxes
    T_=260
    def crop(s,b,others):
        im=Image.open(files[s]); W,H=im.size; bw,bh=b[2]-b[0],b[3]-b[1]; cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
        side=max(bw,bh)*2+max(W,H)*.04; box=[max(0,cx-side/2),max(0,cy-side/2),min(W,cx+side/2),min(H,cy+side/2)]
        im.draft('RGB',(W//2,H//2)); f=W/im.size[0]; cr=im.convert('RGB').crop(tuple(int(v/f) for v in box)); sc=T_/max(cr.size)
        cr=cr.resize((max(1,int(cr.size[0]*sc)),max(1,int(cr.size[1]*sc)))); d=ImageDraw.Draw(cr)
        def rect(bb,col,wd): d.rectangle([(bb[0]-box[0])/f*sc,(bb[1]-box[1])/f*sc,(bb[2]-box[0])/f*sc,(bb[3]-box[1])/f*sc],outline=col,width=wd)
        for g in gt[s]: rect(g[1:],(0,200,160),2)
        rect(b,(240,60,40),3); return cr
    for name,L in [('only_simple',us),('only_complex',uc)]:
        L=sorted(L,key=lambda x:-x[3])[:30]; cols=6; rr=max(1,(len(L)+cols-1)//cols)
        Sh=Image.new('RGB',(cols*T_,rr*(T_+16)),'white'); dr=ImageDraw.Draw(Sh)
        for k,(s,c,b,sc) in enumerate(L):
            X,Y=(k%cols)*T_,(k//cols)*(T_+16); Sh.paste(crop(s,b,None),(X,Y+16)); dr.text((X+2,Y+2),f'{name[5]}{k+1:02d} {s} {c} {sc:.2f}',fill='black')
        Sh.save(f'{O}/{name}_confident_bg.jpg',quality=88)
    print('ok')


if __name__ == '__main__':
    main()

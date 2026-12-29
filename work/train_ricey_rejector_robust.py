from pathlib import Path
from collections import defaultdict
import csv,json,random
import numpy as np
import torch,timm
from torchvision import transforms
from PIL import Image,ImageOps
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from evaluate_ricey_external import ROOT,EXT,phash,distances

torch.set_num_threads(6)
out=ROOT/'reports/ricey_robust'
manifest=json.loads((out/'candidate_split.json').read_text(encoding='utf-8'))
with (out/'predictions.csv').open(encoding='utf-8',newline='') as f: audit=list(csv.DictReader(f))
ck=torch.load(ROOT/'models/rice_classifier_robust/best.pt',map_location='cpu',weights_only=True)
classes=ck['classes']; size=ck.get('image_size',224)
model=timm.create_model(ck['model_name'],pretrained=False,num_classes=len(classes))
model.load_state_dict(ck['state_dict']); model.eval()
tf=transforms.Compose([transforms.Resize((size,size)),transforms.ToTensor(),
                       transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
# Group perceptually similar unsupported examples before splitting.
unknown=[(EXT/r['file'],r['truth']) for r in audit if r['truth'] not in classes and r['excluded_overlap']=='False']
hs=np.asarray([phash(p) for p,_ in unknown],dtype=np.uint64)
parent=list(range(len(hs)))
def find(i):
    while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
    return i
for i in range(len(hs)):
    for j in np.flatnonzero(distances(hs[i],hs[:i])<=8): parent[find(i)]=find(int(j))
groups=defaultdict(list)
for i in range(len(hs)): groups[find(i)].append(i)
byclass=defaultdict(list)
for g in groups.values():
    labels={unknown[i][1] for i in g}
    if len(labels)==1: byclass[next(iter(labels))].append(g)
parts={k:[] for k in ('train','dev','test')}
rng=random.Random(20261228)
for label,gs in sorted(byclass.items()):
    rng.shuffle(gs); n=sum(map(len,gs)); seen=0
    for g in gs:
        key='train' if seen<.70*n else ('dev' if seen<.85*n else 'test')
        parts[key].extend(unknown[i] for i in g); seen+=len(g)
known={k:[(ROOT/r['path'],r['label']) for r in manifest[k]] for k in parts}
print('Unknown split', {k:len(v) for k,v in parts.items()},flush=True)
(out/'rejector_split.json').write_text(json.dumps({k:[{'path':str(p.relative_to(ROOT)),'label':y} for p,y in v] for k,v in parts.items()},indent=2),encoding='utf-8')
@torch.inference_mode()
def features(items):
    from backend.gate import inspect_image
    feats=[]; preds=[]; conf=[]; margin=[]; gates=[]; labels=[]
    for start in range(0,len(items),16):
        xs=[]; ys=[]; gs=[]
        for p,y in items[start:start+16]:
            with Image.open(p) as im:
                im=ImageOps.exif_transpose(im).convert('RGB')
                gs.append(inspect_image(im)['ok']); xs.append(tf(im)); ys.append(y)
        x=torch.stack(xs)
        f=model.forward_features(x)
        embedding=model.forward_head(f,pre_logits=True)
        prob=model.classifier(embedding).softmax(1)
        v,j=prob.topk(2,1)
        feats.append(embedding.numpy()); preds.extend(classes[int(t)] for t in j[:,0])
        conf.extend(v[:,0].tolist()); margin.extend((v[:,0]-v[:,1]).tolist()); gates.extend(gs); labels.extend(ys)
    return np.concatenate(feats),list(zip(labels,preds,conf,margin,gates))
data={}
for k in parts:
    print('Extract',k,flush=True)
    data[k]=features(known[k]+parts[k])
X,meta=data['train']; y=np.array([int(t[0] in classes) for t in meta])
with threadpool_limits(limits=4):
    scaler=StandardScaler().fit(X)
    clf=LogisticRegression(C=.01,class_weight='balanced',max_iter=1500,random_state=20261228)
    clf.fit(scaler.transform(X),y)
def scores(k):
    x,meta=data[k]
    with threadpool_limits(limits=4): s=clf.predict_proba(scaler.transform(x))[:,1]
    return s,meta
dv,dm=scores('dev')
policy=json.loads((out/'candidate_calibration.json').read_text(encoding='utf-8'))['policy']
def base(row):
    truth,pred,conf,margin,gate=row
    return gate and conf>=policy.get(pred,1.1) and margin>=.1
# Choose a cutoff using dev only, requiring zero observed unsupported accepts.
unknown_scores=[float(s) for s,r in zip(dv,dm) if r[0] not in classes]
threshold=float(np.nextafter(max(unknown_scores),np.inf))
def report(k):
    ss,rows=scores(k)
    accepted=[r for s,r in zip(ss,rows) if s>=threshold and base(r)]
    supported=sum(r[0] in classes for r in rows)
    return {'known_n':supported,'unknown_n':len(rows)-supported,'accepted':len(accepted),
            'correct':sum(r[0]==r[1] for r in accepted),
            'unsupported_accepted':sum(r[0] not in classes for r in accepted),
            'known_accepted':sum(r[0] in classes for r in accepted),
            'known_correct':sum(r[0] in classes and r[0]==r[1] for r in accepted)}
result={'threshold':threshold,'dev':report('dev'),'test':report('test'),
        'limitations':['Rejection filter is experimental and trained on four known unsupported classes.',
                       'Other diseases and non-rice images remain unvalidated. External test has been used for aggregate evaluation previously.',
                       'No local expert-confirmed field data. Do not enable automatically.']}
np.savez(ROOT/'models/rice_classifier_robust/rejector.npz',
         mean=scaler.mean_,scale=scaler.scale_,coef=clf.coef_,intercept=clf.intercept_,threshold=threshold)
(out/'rejector_evaluation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2),flush=True)

from pathlib import Path
from collections import defaultdict
import csv, json, random, sys
import numpy as np
import torch, timm
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from PIL import Image, ImageOps
from evaluate_ricey_external import ROOT, EXT, MAP, phash, distances

SEED=20261228
OUT=ROOT/'models/rice_classifier_ricey_candidate'
REPORT=ROOT/'reports/ricey_external'
OUT.mkdir(parents=True,exist_ok=True)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(6)
ck=torch.load(ROOT/'models/rice_classifier_candidate/best.pt',map_location='cpu',weights_only=True)
classes=ck['classes']; size=ck.get('image_size',224)
with (REPORT/'predictions.csv').open(encoding='utf-8',newline='') as f:
    audit=list(csv.DictReader(f))
records=[(EXT/r['file'],r['truth']) for r in audit
         if r['excluded_overlap']=='False' and r['truth'] in classes and r.get('prediction')]
if not records: raise RuntimeError('Run external audit first')

# Group near duplicates before splitting. Mixed-label groups are quarantined.
parent=list(range(len(records)))
def find(i):
    while parent[i]!=i:
        parent[i]=parent[parent[i]]; i=parent[i]
    return i
def union(a,b): parent[find(a)]=find(b)
hs=np.asarray([phash(p) for p,_ in records],dtype=np.uint64)
for i in range(len(hs)):
    for j in np.flatnonzero(distances(hs[i],hs[:i])<=8): union(i,int(j))
groups=defaultdict(list)
for i in range(len(records)): groups[find(i)].append(i)
byclass=defaultdict(list); split={'train':[],'dev':[],'test':[],'quarantine':[]}
for g in groups.values():
    labels={records[i][1] for i in g}
    if len(labels)!=1:
        split['quarantine'].extend(g)
    else: byclass[next(iter(labels))].append(g)
for label,gs in sorted(byclass.items()):
    random.shuffle(gs)
    n=sum(map(len,gs)); targets=[.70*n,.85*n,n]; cursor=0
    for g in gs:
        part='train' if cursor<targets[0] else ('dev' if cursor<targets[1] else 'test')
        split[part].extend(g); cursor+=len(g)
manifest={k:[{'path':str(records[i][0].relative_to(ROOT)),'label':records[i][1]} for i in v] for k,v in split.items()}
(REPORT/'candidate_split.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('Split', {k:len(v) for k,v in split.items()},flush=True)

norm=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
train_tf=transforms.Compose([transforms.RandomResizedCrop(size,scale=(.75,1),ratio=(.8,1.25)),
    transforms.RandomHorizontalFlip(),transforms.RandomRotation(15),
    transforms.RandomApply([transforms.ColorJitter(.2,.2,.2,.03)],p=.7),transforms.ToTensor(),norm])
val_tf=transforms.Compose([transforms.Resize((size,size)),transforms.ToTensor(),norm])
class Images(Dataset):
    def __init__(self,items,tf): self.items,self.tf=items,tf
    def __len__(self): return len(self.items)
    def __getitem__(self,i):
        p,y=self.items[i]
        with Image.open(p) as im: x=self.tf(ImageOps.exif_transpose(im).convert('RGB'))
        return x,classes.index(y)
def original(part,tf): return Images([records[i] for i in split[part]],tf)
old=datasets.ImageFolder(ROOT/'data/processed/train',transform=train_tf)
assert old.classes==classes
old_items=[(Path(p),classes[y]) for p,y in old.samples]
new_items=[records[i] for i in split['train']]
train=Images(old_items+new_items,train_tf)
counts=defaultdict(int)
for _,c in old_items: counts[c]+=1
weights=[.70/len(classes)/counts[c] for _,c in old_items]
nc=defaultdict(int)
for _,c in new_items: nc[c]+=1
weights += [.30/len(nc)/nc[c] for _,c in new_items]
sampler=WeightedRandomSampler(weights,4200,replacement=True)
tl=DataLoader(train,batch_size=16,sampler=sampler,num_workers=0)
val=datasets.ImageFolder(ROOT/'data/processed/val',transform=val_tf)
assert val.classes==classes
# Fixed balanced internal validation subset.
rng=random.Random(SEED); ix=[]
for j in range(len(classes)):
    ids=[i for i,(_,y) in enumerate(val.samples) if y==j]
    ix.extend(rng.sample(ids,min(80,len(ids))))
vl=DataLoader(torch.utils.data.Subset(val,ix),batch_size=24,num_workers=0)
dl=DataLoader(original('dev',val_tf),batch_size=24,num_workers=0)
test=DataLoader(original('test',val_tf),batch_size=24,num_workers=0)
model=timm.create_model(ck['model_name'],pretrained=False,num_classes=len(classes))
model.load_state_dict(ck['state_dict'])
for p in model.parameters(): p.requires_grad=False
for mod in (model.blocks[-2:],model.conv_head,model.bn2,model.classifier):
    for p in mod.parameters(): p.requires_grad=True
params=[p for p in model.parameters() if p.requires_grad]
opt=torch.optim.AdamW(params,lr=3e-5,weight_decay=.01)
lossfn=nn.CrossEntropyLoss(label_smoothing=.03)
@torch.inference_mode()
def evaluate(loader):
    model.eval()
    cm=torch.zeros(len(classes),len(classes),dtype=torch.long)
    for x,y in loader:
        pred=model(x).argmax(1)
        cm+=torch.bincount(y*len(classes)+pred,minlength=len(classes)**2).reshape_as(cm)
    n=cm.sum(1); valid=n>0
    return {'accuracy':float(cm.diag().sum()/n.sum()),
            'macro_recall':float((cm.diag()[valid]/n[valid]).mean()),'matrix':cm.tolist()}
history=[]
def score(a,b): return .5*a['macro_recall']+.5*b['macro_recall']
a,b=evaluate(vl),evaluate(dl)
best=score(a,b)
def save(a,b,epoch):
    torch.save(dict(ck,state_dict=model.state_dict(),val_acc=a['accuracy']),OUT/'best.pt')
    (OUT/'metrics.json').write_text(json.dumps({'epoch':epoch,'internal_dev':a,'external_dev':b,'history':history},indent=2),encoding='utf-8')
history.append({'epoch':0,'internal':a,'external':b})
save(a,b,0)
print('Initial',best,a['accuracy'],b['accuracy'],flush=True)
for epoch in range(1,5):
    model.train()
    for mod in (model.conv_stem,model.bn1,model.blocks[:-2]): mod.eval()
    total=0
    for step,(x,y) in enumerate(tl,1):
        opt.zero_grad(set_to_none=True)
        loss=lossfn(model(x),y); loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.0); opt.step(); total+=float(loss)
        if step%100==0: print('Epoch',epoch,'step',step,'/',len(tl),flush=True)
    a,b=evaluate(vl),evaluate(dl)
    history.append({'epoch':epoch,'internal':a,'external':b})
    print('Epoch',epoch,'loss',total/len(tl),'internal',a['accuracy'],'external',b['accuracy'],'score',score(a,b),flush=True)
    if score(a,b)>best:
        best=score(a,b); save(a,b,epoch)
        print('Saved candidate',flush=True)
model.load_state_dict(torch.load(OUT/'best.pt',map_location='cpu',weights_only=True)['state_dict'])
result=evaluate(test)
(OUT/'external_test.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print('Final external holdout',result,flush=True)

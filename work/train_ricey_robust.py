from pathlib import Path
from collections import Counter
import json,random
import torch,timm
from torch import nn
from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler,Subset
from torchvision import transforms,datasets
from PIL import Image,ImageOps

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'models/rice_classifier_robust'
OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(6)
torch.manual_seed(7041); random.seed(7041)
ck=torch.load(ROOT/'models/rice_classifier_ricey_candidate/best.pt',map_location='cpu',weights_only=True)
classes=ck['classes']; size=ck.get('image_size',224)
manifest=json.loads((ROOT/'reports/ricey_external/candidate_split.json').read_text(encoding='utf-8'))
norm=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
aug=transforms.Compose([
    transforms.RandomResizedCrop(size,scale=(.60,1),ratio=(.75,1.33)),
    transforms.RandomHorizontalFlip(),transforms.RandomRotation(20),
    transforms.RandomApply([transforms.ColorJitter(.35,.4,.55,.06)],p=.85),
    transforms.RandomApply([transforms.GaussianBlur(3,sigma=(.1,1.1))],p=.12),
    transforms.ToTensor(),norm,transforms.RandomErasing(p=.08,scale=(.02,.06))])
valtf=transforms.Compose([transforms.Resize((size,size)),transforms.ToTensor(),norm])
class Images(Dataset):
    def __init__(self,items,tf): self.items,self.tf=items,tf
    def __len__(self): return len(self.items)
    def __getitem__(self,i):
        p,c=self.items[i]
        with Image.open(p) as im: x=self.tf(ImageOps.exif_transpose(im).convert('RGB'))
        return x,classes.index(c)
def ext(k,tf):
    return Images([(ROOT/r['path'],r['label']) for r in manifest[k]],tf)
old=datasets.ImageFolder(ROOT/'data/processed/train')
assert old.classes==classes
olditems=[(Path(p),classes[y]) for p,y in old.samples]
newitems=[(ROOT/r['path'],r['label']) for r in manifest['train']]
oc=Counter(c for _,c in olditems); nc=Counter(c for _,c in newitems)
weights=[.55/len(oc)/oc[c] for _,c in olditems]
weights += [.45/nc[c] for _,c in newitems]
train=DataLoader(Images(olditems+newitems,aug),batch_size=16,
                 sampler=WeightedRandomSampler(weights,3200,replacement=True),num_workers=0)
iv=datasets.ImageFolder(ROOT/'data/processed/val',transform=valtf)
assert iv.classes==classes
rng=random.Random(7041); ids=[]
for j in range(len(classes)):
    ix=[i for i,(_,y) in enumerate(iv.samples) if y==j]
    ids.extend(rng.sample(ix,min(80,len(ix))))
internal=DataLoader(Subset(iv,ids),batch_size=24,num_workers=0)
dev=DataLoader(ext('dev',valtf),batch_size=24,num_workers=0)
model=timm.create_model(ck['model_name'],pretrained=False,num_classes=len(classes))
model.load_state_dict(ck['state_dict'])
for p in model.parameters(): p.requires_grad=False
for mod in (model.blocks[-2:],model.conv_head,model.bn2,model.classifier):
    for p in mod.parameters(): p.requires_grad=True
params=[p for p in model.parameters() if p.requires_grad]
opt=torch.optim.AdamW(params,lr=1.5e-5,weight_decay=.01)
lossfn=nn.CrossEntropyLoss(label_smoothing=.03)
@torch.inference_mode()
def evaluate(loader):
    model.eval()
    cm=torch.zeros(len(classes),len(classes),dtype=torch.long)
    for x,y in loader:
        pred=model(x).argmax(1)
        cm+=torch.bincount(y*len(classes)+pred,minlength=len(classes)**2).reshape_as(cm)
    n=cm.sum(1); valid=n>0
    recall=cm.diag()/n.clamp_min(1)
    h=classes.index('healthy'); b=classes.index('blast'); s=classes.index('sheath_blight')
    return {'accuracy':float(cm.diag().sum()/n.sum()),'macro':float(recall[valid].mean()),
            'blast':float(recall[b]),'sheath':float(recall[s]),
            'false_healthy':int(cm[:,h].sum()-cm[h,h]),'matrix':cm.tolist()}
def score(a,b):
    return .35*a['macro']+.45*b['macro']+.10*b['blast']+.10*b['sheath']-.001*b['false_healthy']
history=[]
def save(epoch,a,b):
    torch.save(dict(ck,state_dict=model.state_dict(),val_acc=a['accuracy']),OUT/'best.pt')
    (OUT/'metrics.json').write_text(json.dumps({'epoch':epoch,'internal':a,'external_dev':b,'history':history},indent=2),encoding='utf-8')
a,b=evaluate(internal),evaluate(dev)
best=score(a,b); history.append({'epoch':0,'internal':a,'external':b}); save(0,a,b)
print('Baseline',best,a['accuracy'],b,flush=True)
for epoch in range(1,4):
    model.train()
    for mod in (model.conv_stem,model.bn1,model.blocks[:-2]): mod.eval()
    for step,(x,y) in enumerate(train,1):
        opt.zero_grad(set_to_none=True)
        loss=lossfn(model(x),y); loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.0); opt.step()
        if step%100==0: print('Epoch',epoch,'step',step,'/',len(train),flush=True)
    a,b=evaluate(internal),evaluate(dev)
    history.append({'epoch':epoch,'internal':a,'external':b})
    value=score(a,b)
    print('Epoch',epoch,'score',value,'internal',a['accuracy'],'external',b,flush=True)
    if value>best: best=value; save(epoch,a,b); print('Saved improved candidate',flush=True)
print('Training complete',flush=True)

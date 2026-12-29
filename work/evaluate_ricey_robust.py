from pathlib import Path
import json
import torch,timm
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms,datasets
from PIL import Image,ImageOps
ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(6)
dirs=['rice_classifier_ricey_candidate','rice_classifier_robust']
models=[]
for d in dirs:
    ck=torch.load(ROOT/'models'/d/'best.pt',map_location='cpu',weights_only=True)
    if not models: classes=ck['classes']; size=ck.get('image_size',224)
    assert ck['classes']==classes
    m=timm.create_model(ck['model_name'],pretrained=False,num_classes=len(classes))
    m.load_state_dict(ck['state_dict']); m.eval(); models.append(m)
tf=transforms.Compose([transforms.Resize((size,size)),transforms.ToTensor(),
                       transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
class Images(Dataset):
    def __init__(self,items): self.items=items
    def __len__(self): return len(self.items)
    def __getitem__(self,i):
        p,c=self.items[i]
        with Image.open(p) as im: x=tf(ImageOps.exif_transpose(im).convert('RGB'))
        return x,classes.index(c)
split=json.loads((ROOT/'reports/ricey_external/candidate_split.json').read_text(encoding='utf-8'))
ext=Images([(ROOT/r['path'],r['label']) for r in split['test']])
old=datasets.ImageFolder(ROOT/'data/processed/val',transform=tf)
assert old.classes==classes
@torch.inference_mode()
def evaluate(ds):
    cms=[torch.zeros(len(classes),len(classes),dtype=torch.long) for _ in models]
    for x,y in DataLoader(ds,batch_size=24,num_workers=0):
        for m,cm in zip(models,cms):
            p=m(x).argmax(1)
            cm+=torch.bincount(y*len(classes)+p,minlength=len(classes)**2).reshape_as(cm)
    out={}
    for name,cm in zip(dirs,cms):
        n=cm.sum(1); valid=n>0; recall=cm.diag()/n.clamp_min(1)
        h=classes.index('healthy')
        out[name]={'n':int(n.sum()),'accuracy':float(cm.diag().sum()/n.sum()),
                   'macro_recall':float(recall[valid].mean()),
                   'per_class_recall':{c:float(recall[i]) if n[i] else None for i,c in enumerate(classes)},
                   'false_healthy':int(cm[:,h].sum()-cm[h,h]),'matrix':cm.tolist()}
    return out
result={'external_holdout':evaluate(ext),'internal_validation':evaluate(old),
        'note':'External holdout was previously evaluated in aggregate. Internal validation was used for checkpoint selection.'}
(ROOT/'reports/ricey_external/robust_comparison.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2),flush=True)

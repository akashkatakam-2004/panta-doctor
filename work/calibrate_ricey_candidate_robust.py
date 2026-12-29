from pathlib import Path
import csv,json,sys,math
import torch,timm
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms,datasets
from PIL import Image,ImageOps
from evaluate_ricey_external import ROOT,EXT
sys.path.insert(0,str(ROOT))
from backend.gate import inspect_image

torch.set_num_threads(6)
out=ROOT/'reports/ricey_robust'
ck=torch.load(ROOT/'models/rice_classifier_robust/best.pt',map_location='cpu',weights_only=True)
classes=ck['classes']; size=ck.get('image_size',224)
model=timm.create_model(ck['model_name'],pretrained=False,num_classes=len(classes))
model.load_state_dict(ck['state_dict']); model.eval()
tf=transforms.Compose([transforms.Resize((size,size)),transforms.ToTensor(),
                       transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
manifest=json.loads((out/'candidate_split.json').read_text(encoding='utf-8'))
with (out/'predictions.csv').open(encoding='utf-8',newline='') as f: audit=list(csv.DictReader(f))
class Images(Dataset):
    def __init__(self,items): self.items=items
    def __len__(self): return len(self.items)
    def __getitem__(self,i):
        p,y=self.items[i]
        with Image.open(p) as im:
            im=ImageOps.exif_transpose(im).convert('RGB')
            gate=inspect_image(im)['ok']
            return tf(im),y,gate
def external(part):
    return Images([(ROOT/r['path'],r['label']) for r in manifest[part]])
internal=datasets.ImageFolder(ROOT/'data/processed/val')
assert internal.classes==classes
internal=Images([(Path(p),classes[y]) for p,y in internal.samples])
unknown=Images([(EXT/r['file'],r['truth']) for r in audit if r['truth'] not in classes and r['excluded_overlap']=='False'])
@torch.inference_mode()
def collect(ds):
    rows=[]
    for x,y,g in DataLoader(ds,batch_size=16,num_workers=0):
        vals,idx=model(x).softmax(1).topk(2,1)
        for truth,gate,v,j in zip(y,g,vals,idx):
            rows.append({'truth':truth,'pred':classes[int(j[0])],'conf':float(v[0]),
                         'margin':float(v[0]-v[1]),'gate':bool(gate)})
    return rows
print('Collect internal validation',flush=True); iv=collect(internal)
print('Collect external dev',flush=True); dv=collect(external('dev'))
def accepted(r,policy):
    return r['gate'] and r['conf']>=policy.get(r['pred'],1.1) and r['margin']>=.1
policy={c:1.1 for c in classes}
# Only classes with external positive examples can be considered.
for c in ('blast','brown_spot','sheath_blight'):
    choices=[]
    for t in (.7,.75,.8,.85,.9,.93,.95,.97,.98,.99,.995,.999):
        def select(rs): return [r for r in rs if r['gate'] and r['pred']==c and r['conf']>=t and r['margin']>=.1]
        a,b=select(iv),select(dv)
        if len(a)>=20 and len(b)>=10 and sum(r['truth']==c for r in a)/len(a)>=.98 and sum(r['truth']==c for r in b)/len(b)>=.95:
            choices.append((len(b),len(a),t))
    if choices: policy[c]=max(choices)[2]
def wilson(k,n):
    if not n: return None
    z=1.96; p=k/n; d=1+z*z/n
    return [round((p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/d,4),
            round((p+z*z/(2*n)+z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/d,4)]
def stats(rs):
    ac=[r for r in rs if accepted(r,policy)]
    ok=sum(r['pred']==r['truth'] for r in ac)
    return {'n':len(rs),'raw_accuracy':round(sum(r['pred']==r['truth'] for r in rs)/len(rs),4) if rs else None,
            'accepted':len(ac),'correct':ok,'coverage':round(len(ac)/len(rs),4) if rs else None,
            'accepted_accuracy':round(ok/len(ac),4) if ac else None,'accepted_accuracy_95ci':wilson(ok,len(ac)),
            'false_healthy':sum(r['pred']=='healthy' and r['truth']!='healthy' for r in ac)}
print('Policy',policy,flush=True)
print('Collect external holdout',flush=True); te=collect(external('test'))
print('Collect unsupported stress test',flush=True); un=collect(unknown)
result={'policy':policy,'internal_validation':stats(iv),'external_dev':stats(dv),
        'external_holdout':stats(te),'unsupported_stress':stats(un),
        'holdout_by_class':{c:stats([r for r in te if r['truth']==c]) for c in sorted(set(r['truth'] for r in te))},
        'limitations':['Exploratory only. Thresholds selected on internal validation and external dev.',
                       'External dataset was previously evaluated in aggregate. Holdout is not a new field study.',
                       'Unsupported classes may be accepted as known classes. No local expert field validation.']}
(out/'candidate_calibration.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2),flush=True)

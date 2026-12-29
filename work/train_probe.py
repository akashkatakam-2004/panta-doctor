from pathlib import Path
import torch,timm,numpy as np,json,random
from PIL import Image,ImageOps
from torchvision import transforms as T
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from sklearn.metrics import confusion_matrix
root=Path(__file__).resolve().parents[1]
out=root/'models/rice_classifier_robust'
rep=root/'reports/ricey_robust'
torch.set_num_threads(6)
ck=torch.load(out/'best.pt',weights_only=True,map_location='cpu')
m=timm.create_model(ck['model_name'],pretrained=False,num_classes=6)
m.load_state_dict(ck['state_dict']); m.eval()
tf=T.Compose([T.Resize((224,224)),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
rng=random.Random(301)
splits=[json.loads((rep/f).read_text()) for f in ('candidate_split.json','rejector_split.json')]
@torch.inference_mode()
def extract(name):
 cache=root/'work'/('probe_'+name+'.npz')
 if cache.exists():
  with np.load(cache) as z:return z['x'],z['y']
 rows=[]
 if name!='internal':
  for split in splits:rows.extend([(root/r['path'],r['label']) for r in split[name]])
 if name in ('internal','train'):
  for c in ck['classes']:
   paths=sorted((root/'data/processed'/('val' if name=='internal' else 'train')/c).glob('*'))
   rows.extend((p,c) for p in (paths if name=='internal' else rng.sample(paths,min(240,len(paths)))))
 xs=[]
 for i in range(0,len(rows),24):
  batch=[]
  for p,c in rows[i:i+24]:
   with Image.open(p) as im:batch.append(tf(ImageOps.exif_transpose(im).convert('RGB')))
  xs.append(m.forward_head(m.forward_features(torch.stack(batch)),pre_logits=True).numpy())
  if i%480==0:print(name,i,len(rows),flush=True)
 x=np.concatenate(xs); y=np.array([r[1] for r in rows])
 np.savez(cache,x=x,y=y)
 return x,y
x,y=extract('train')
dev,dy=extract('dev')
with threadpool_limits(4):
 best=-1
 for C in [.001,.01,.1]:
  model=LogisticRegression(C=C,max_iter=500,class_weight='balanced').fit(x,y)
  score=model.score(dev,dy)
  print(C,score,flush=True)
  if score>best:best=score; chosen=model
 np.savez(out/'probe.npz',coef=chosen.coef_,bias=chosen.intercept_,classes=chosen.classes_)
 result={}
 for k in ['dev','test','internal']:
  xx,yy=extract(k); pred=chosen.predict(xx)
  known=np.isin(yy,ck['classes'])
  result[k]=dict(classes=chosen.classes_.tolist(),n=len(yy),correct=int((pred==yy).sum()),known_correct=int(((pred==yy)&known).sum()),false_healthy=int(((yy!='healthy')&(pred=='healthy')).sum()),matrix=confusion_matrix(yy,pred,labels=chosen.classes_).tolist())
  print(k,str(result[k])[:310],flush=True)
 (rep/'probe.json').write_text(json.dumps(result,indent=2))

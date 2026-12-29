from pathlib import Path
import copy,json,random
import torch,timm
from torch import nn
from torchvision import datasets,transforms
from torch.utils.data import DataLoader

root=Path(__file__).resolve().parents[1]
torch.set_num_threads(8)
torch.manual_seed(123);random.seed(123)
ck=torch.load(root/"models/rice_classifier/best.pt",map_location="cpu",weights_only=True)
classes=ck["classes"];size=ck.get("image_size",224)
norm=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
train_tf=transforms.Compose([transforms.RandomResizedCrop(size,scale=(.75,1),ratio=(.8,1.25)),transforms.RandomHorizontalFlip(),transforms.RandomRotation(18),transforms.RandomApply([transforms.ColorJitter(.25,.25,.2,.04)],p=.8),transforms.ToTensor(),norm,transforms.RandomErasing(p=.12,scale=(.02,.08))])
val_tf=transforms.Compose([transforms.Resize((size,size)),transforms.ToTensor(),norm])
tr=datasets.ImageFolder(root/"data/processed/train",train_tf)
va=datasets.ImageFolder(root/"data/processed/val",val_tf)
assert tr.classes==va.classes==classes
tl=DataLoader(tr,batch_size=16,shuffle=True,num_workers=0)
vl=DataLoader(va,batch_size=24,shuffle=False,num_workers=0)
model=timm.create_model(ck["model_name"],pretrained=False,num_classes=len(classes))
model.load_state_dict(ck["state_dict"])
for p in model.parameters(): p.requires_grad=False
for mod in (model.blocks[-2:],model.conv_head,model.bn2,model.classifier):
 for p in mod.parameters(): p.requires_grad=True
opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=0.000035,weight_decay=.01)
lossfn=nn.CrossEntropyLoss(label_smoothing=.05)
out=root/"models/rice_classifier_candidate";out.mkdir(exist_ok=True)
@torch.inference_mode()
def evaluate():
 model.eval()
 cm=torch.zeros(len(classes),len(classes),dtype=torch.long)
 for x,y in vl:
  pred=model(x).argmax(1)
  for a,b in zip(y.tolist(),pred.tolist()): cm[a,b]+=1
 acc=cm.diag().sum().item()/cm.sum().item()
 recall=(cm.diag()/cm.sum(1).clamp_min(1)).mean().item()
 h=classes.index("healthy")
 false_h=cm[:,h].sum().item()-cm[h,h].item()
 return acc,recall,false_h,cm.tolist()
base=evaluate()
print("Baseline",base[:3],flush=True)
best=(base[1],-base[2],base[0])
for epoch in range(1,4):
 model.train()
 # Keep frozen batch-normalization statistics fixed.
 for mod in (model.conv_stem,model.bn1,model.blocks[:-2]): mod.eval()
 total=0
 for i,(x,y) in enumerate(tl,1):
  opt.zero_grad(set_to_none=True)
  loss=lossfn(model(x),y);loss.backward()
  torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0)
  opt.step();total+=loss.item()
  if i%100==0: print("epoch",epoch,"batch",i,"/",len(tl),flush=True)
 acc,macro,fh,cm=evaluate()
 print("Epoch",epoch,"loss",total/len(tl),"acc",acc,"macro_recall",macro,"false_healthy",fh,flush=True)
 score=(macro,-fh,acc)
 if score>best:
  best=score
  candidate=dict(ck,state_dict=model.state_dict(),val_acc=acc)
  torch.save(candidate,out/"best.pt")
  (out/"metrics.json").write_text(json.dumps({"baseline":base,"candidate":[acc,macro,fh,cm],"epoch":epoch},indent=2),encoding="utf-8")
  print("Saved improved candidate",flush=True)
print("Finished",flush=True)

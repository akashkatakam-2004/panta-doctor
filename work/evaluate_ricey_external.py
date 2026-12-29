from pathlib import Path
from collections import Counter
import csv, hashlib, json, sys
import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn
import torch, timm
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.gate import inspect_image

EXT = ROOT / 'data/external/RiceyLeafDisease/Original/Original Images'
OUT = ROOT / 'reports/ricey_external'
OUT.mkdir(parents=True, exist_ok=True)
EXTS = {'.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff'}
MAP = {'Leaf Blast':'blast','Brown Spot':'brown_spot','Healthy Rice Leaf':'healthy',
       'Sheath Blight':'sheath_blight','Bacterial Leaf Blight':'bacterial_leaf_blight',
       'Leaf scald':'leaf_scald','Narrow Brown Leaf Spot':'narrow_brown_leaf_spot','Rice Hispa':'hispa'}

def paths(root):
    return sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in EXTS)

def digest(p):
    h=hashlib.md5()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()

def phash(p):
    with Image.open(p) as im:
        im=ImageOps.exif_transpose(im).convert('L').resize((32,32), Image.Resampling.LANCZOS)
        low=dctn(np.asarray(im,dtype=np.float32),type=2,norm='ortho')[:8,:8].ravel()
    bits=low>np.median(low[1:])
    return np.packbits(bits).view(np.uint64)[0]

def distances(h, hashes):
    xor=np.bitwise_xor(h,hashes)
    return np.unpackbits(xor.view(np.uint8).reshape(-1,8),axis=1).sum(axis=1)

def main():
    torch.set_num_threads(6)
    refs=paths(ROOT/'data/processed/train')+paths(ROOT/'data/processed/val')
    if not refs: raise RuntimeError('No training/validation reference images')
    exact={}; hashes=[]; valid=[]
    for p in refs:
        try:
            exact[digest(p)]=p
            hashes.append(phash(p)); valid.append(p)
        except Exception as e: print('Reference error',p,type(e).__name__,flush=True)
    hashes=np.asarray(hashes,dtype=np.uint64)
    rows=[]; eligible=[]
    for p in paths(EXT):
        row={'file':str(p.relative_to(EXT)), 'truth':MAP.get(p.parent.name,p.parent.name)}
        try:
            same=exact.get(digest(p))
            ds=distances(phash(p),hashes); j=int(ds.argmin())
            row.update(exact_overlap=bool(same),nearest_phash_distance=int(ds[j]),
                       nearest_reference=str(same or valid[j]),
                       excluded_overlap=bool(same or ds[j]<=8))
            if not row['excluded_overlap']: eligible.append((p,row))
        except Exception as e:
            row.update(error=type(e).__name__,excluded_overlap=True)
        rows.append(row)
    print('Overlap audit',len(rows),'eligible',len(eligible),flush=True)
    directory=ROOT/'models/rice_classifier'
    ck=torch.load(directory/'best.pt',map_location='cpu',weights_only=True)
    config=json.loads((directory/'ensemble.json').read_text())
    ck2=torch.load(directory/config['candidate'],map_location='cpu',weights_only=True)
    classes=ck['classes']; size=ck.get('image_size',224)
    assert classes==ck2['classes'] and ck['model_name']==ck2['model_name']
    models=[]
    for c in (ck,ck2):
        m=timm.create_model(c['model_name'],pretrained=False,num_classes=len(classes))
        m.load_state_dict(c['state_dict']); m.eval(); models.append(m)
    tf=transforms.Compose([transforms.Resize((size,size)),transforms.ToTensor(),
                           transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    floor=float(ck.get('conf_threshold',.6))
    batch=[]; batchrows=[]
    def infer():
        if not batch: return
        x=torch.stack(batch)
        with torch.inference_mode():
            probs=sum(m(x).softmax(1) for m in models)/len(models)
        for probs_i,row in zip(probs,batchrows):
            vals,idx=probs_i.topk(2)
            name=classes[int(idx[0])]; conf=float(vals[0]); margin=conf-float(vals[1])
            accepted=row['gate_ok'] and conf>=max(floor,config['thresholds'].get(name,1.0)) and margin>=.1
            row.update(prediction=name,confidence=round(conf,6),margin=round(margin,6),
                       accepted=bool(accepted),supported=row['truth'] in classes)
        batch.clear(); batchrows.clear()
    for i,(p,row) in enumerate(eligible,1):
        try:
            with Image.open(p) as im:
                gate=inspect_image(im)
                x=tf(im.convert('RGB'))
            row['gate_ok']=bool(gate['ok']); row['gate_status']=gate['status']
            batch.append(x); batchrows.append(row)
        except Exception as e: row['error']=type(e).__name__
        if len(batch)>=12: infer()
        if i%100==0: print('Evaluated',i,'/',len(eligible),flush=True)
    infer()
    fields=['file','truth','exact_overlap','nearest_phash_distance','nearest_reference','excluded_overlap',
            'error','gate_ok','gate_status','prediction','confidence','margin','accepted','supported']
    with (OUT/'predictions.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    scored=[r for r in rows if 'prediction' in r]
    supported=[r for r in scored if r['supported']]
    accepted=[r for r in supported if r['accepted']]
    unknown=[r for r in scored if not r['supported']]
    def ratio(a,b): return round(a/b,4) if b else None
    def stats(rs):
        n=len(rs); ok=sum(r['prediction']==r['truth'] for r in rs)
        ac=[r for r in rs if r['accepted']]
        return {'n':n,'raw_correct':ok,'raw_accuracy':ratio(ok,n),'accepted':len(ac),
                'coverage':ratio(len(ac),n),'accepted_accuracy':ratio(sum(r['prediction']==r['truth'] for r in ac),len(ac)),
                'false_healthy_accepted':sum(r['prediction']=='healthy' and r['truth']!='healthy' for r in ac)}
    summary={'total_originals':len(rows),'exact_overlap':sum(bool(r.get('exact_overlap')) for r in rows),
             'excluded_overlap_or_read_error':sum(bool(r.get('excluded_overlap')) for r in rows),
             'phash_exclusion_distance':8,'scored':len(scored),'supported':stats(supported),
             'per_supported_class':{c:stats([r for r in supported if r['truth']==c]) for c in classes},
             'unsupported':{'n':len(unknown),'accepted':sum(bool(r['accepted']) for r in unknown),
                            'by_class':{c:{'n':sum(r['truth']==c for r in unknown),
                                           'accepted':sum(r['truth']==c and r['accepted'] for r in unknown)}
                                        for c in sorted(set(r['truth'] for r in unknown))}},
             'supported_confusion':{c:dict(Counter(r['prediction'] for r in supported if r['truth']==c)) for c in classes},
             'limitations':['Perceptual hash screening is heuristic; shared source or transformed duplicates may remain.',
                            'Publisher labels are not independent local expert confirmation.',
                            'Originals only; augmented images excluded. No thresholds tuned on this set.',
                            'Raw accuracy ignores abstention and image gate. Unsupported classes cannot be named by this model.']}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__': main()

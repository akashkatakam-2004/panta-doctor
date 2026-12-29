"""Evaluate the running scanner on a separate, confirmed field batch."""
import csv,hashlib,json,requests
from collections import Counter
from pathlib import Path
from datetime import date

ROOT=Path(__file__).resolve().parents[1]
def run():
    data=ROOT/'data/real_test'
    report=ROOT/'reports/real_test_report.md'
    guides=json.loads((ROOT/'data/advice/rice_advice_en.json').read_text(encoding='utf-8-sig'))
    aliases={s.lower().replace(' ','_'):k for k,v in guides.items() for s in (k,v['display_en'],v['display_te'])}
    with (data/'labels.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    photos=data/'images'
    seen={p.stem for p in (ROOT/'data/processed').glob('*/*/*')}
    field=set()
    batch=[]
    for row in rows:
        p=(photos/row['filename']).resolve()
        if p.parent!=photos.resolve() or not p.is_file(): raise ValueError('Missing field image '+str(p))
        if row['confirmed_by'].strip().lower() in ('','pending','unknown','unconfirmed','n/a'): raise ValueError('Missing reviewer '+p.name)
        date.fromisoformat(row['date'])
        key=aliases[row['disease'].strip().lower().replace(' ','_')]
        digest=hashlib.md5(p.read_bytes()).hexdigest()
        if digest in seen: raise ValueError('Duplicate photo '+p.name)
        seen.add(digest); field.add(digest)
        batch.append((p,key))
    if len(batch)<30:
        msg=f'Field validation pending. {len(batch)} labeled photos with reviewer entries. At least 30 required. Accuracy unavailable.'
        print(msg)
        if not report.exists() or 'Field validation pending' in report.read_text(encoding='utf8'):
            report.write_text('# Rice field evaluation\n\n'+msg+'\n',encoding='utf8')
        return
    with requests.Session() as client:
        for p in (ROOT/'data/external/RiceyLeafDisease/Original').rglob('*'):
            if p.is_file() and hashlib.md5(p.read_bytes()).hexdigest() in field:
                raise ValueError('Check possible external dataset overlap '+p.name)
        results=[]
        for p,key in batch:
            with p.open('rb') as img:
                res=client.post('http://127.0.0.1:7860/predict',files={'file':(p.name,img)},data={'experimental':True},timeout=60)
            res.raise_for_status()
            d=res.json()
            ranked=[m['key'] for m in d.get('matches',[])]
            results.append([p.name,key,d['status'],ranked[0] if ranked else 'rejected',d.get('suggested_key') or 'review',int(key in ranked)])
    with (report.parent/'real_test_predictions.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f); w.writerow(['filename','truth','status','first_match','filtered_suggestion','in_first_three']);w.writerows(results)
    n=len(results)
    passed=[r for r in results if r[4]!='review']
    lines=['# Rice field evaluation','',f'First match accuracy including rejected photos as misses {sum(r[1]==r[3] for r in results)/n:.1%}',
           f'Suggestions passing the filter {len(passed)}/{n}. Correct among those {sum(r[1]==r[4] for r in passed)}/{len(passed)}.',
           f'True class in first three {sum(r[-1] for r in results)}/{n}.',
           'Confidence calibration unavailable because the scanner does not expose calibrated probabilities.','',
           '## First match confusion matrix','','|Actual|Recall|'+'|'.join([*guides,'rejected'])+'|','|---'*(len(guides)+3)+'|']
    for key in guides:
        counts=Counter(r[3] for r in results if r[1]==key)
        if counts: lines.append(f'|{key}|{counts[key]/sum(counts.values()):.1%}|'+ '|'.join(str(counts[c]) for c in [*guides,'rejected'])+'|')
    report.write_text('\n\n'.join(lines[:7])+'\n'+'\n'.join(lines[7:]),encoding='utf8')
if __name__=='__main__': run()

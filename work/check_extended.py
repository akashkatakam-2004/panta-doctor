import requests,json
from pathlib import Path
from collections import Counter
rep=Path('reports/ricey_robust')
s=requests.Session()
url='http://127.0.0.1:7860'
def scan(p):
 r=s.post(url+'/predict',files={'file':(p.name,p.read_bytes())},data={'experimental':'true'},timeout=60)
 r.raise_for_status()
 return r.json()
print(s.get(url+'/health').json(),flush=True)
for n in ['f1.webp','hi.webp','h1.webp']:
 p=Path.home()/'Downloads'/n
 if p.exists():
  d=scan(p)
  print(n,d['status'],[m['key'] for m in d.get('matches',[])],flush=True)
report={}
for part in ['candidate','rejector']:
 c=Counter()
 for row in json.loads((rep/(part+'_split.json')).read_text())['test']:
  d=scan(Path(row['path'])); label=row['label']
  matches=[m['key'] for m in d.get('matches',[])]
  c['n']+=1
  c[d['status']]+=1
  c['top_three']+=label in matches
  c['top_one']+=matches[:1]==[label]
  c['wrong_suggestions']+=bool(d.get('suggested_key') and d['suggested_key']!=label)
  assert not d.get('disease_key') and d.get('footer_te') and d.get('footer_en')
  assert d.get('suggested_key')!='healthy'
 report[part]=dict(c); print(part,c,flush=True)
(rep/'scanner_api.json').write_text(json.dumps(report,indent=2))

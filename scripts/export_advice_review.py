from pathlib import Path
import csv,json
root=Path(__file__).resolve().parents[1]
data=json.loads((root/'data/advice/rice_advice_en.json').read_text(encoding='utf8'))
with (root/'reports/officer_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f)
 w.writerow(['key','English','Telugu','Cause','కారణం','Check','లక్షణాలు','Steps','చర్యలు','Source','Additional reference','Review decision','Corrections','Reviewer','Date'])
 for key,v in data.items():
  w.writerow([key,v['display_en'],v['display_te'],v['cause_en'],v['cause_te'],v['check_en'],v['check_te'],' '.join(v['advice_en']),' '.join(v['advice_te']),v['reference'],v.get('vector_reference',''),'','','',''])

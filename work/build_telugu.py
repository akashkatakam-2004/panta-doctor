import ctypes as c, sys, wave,json
from pathlib import Path
sys.path.insert(0,'work/voice_lib')
import espeakng_loader as es
lib=es.load_library()
rate=lib.espeak_Initialize(2,0,es.get_data_path().encode(),0)
assert rate>0 and lib.espeak_SetVoiceByName(b'te')==0
lib.espeak_SetParameter(1,145,0)
chunks=[]
@c.CFUNCTYPE(c.c_int,c.c_void_p,c.c_int,c.c_void_p)
def receive(buf,n,ev):
 if buf and n: chunks.append(c.string_at(buf,n*2))
 return 0
lib.espeak_SetSynthCallback(receive)
out=Path('frontend/audio');out.mkdir(exist_ok=True)
def save(k,text):
 chunks.clear()
 b=text.encode()
 assert lib.espeak_Synth(b,c.c_size_t(len(b)+1),0,1,0,1,None,None)==0
 assert sum(map(len,chunks))>rate
 with wave.open(str(out/(k+'.wav')),'wb') as w:
  w.setparams((1,2,rate,0,'NONE','NONE'));w.writeframes(b''.join(chunks))
warning='ఇది నిర్ధారణ కాదు. చర్య తీసుకునే ముందు వ్యవసాయ అధికారిని సంప్రదించండి. '
save('review',warning+'ఆకును పరిశీలించి క్రింద ఉన్న పోలికలను చూడండి.')
for k,v in json.loads(Path('data/advice/rice_advice_en.json').read_text(encoding='utf-8-sig')).items():
 save(k,warning+' '.join([v['display_te']+'.',v['cause_te'],v['check_te'],*v['advice_te']]))
print(rate,len(list(out.glob('*.wav'))))

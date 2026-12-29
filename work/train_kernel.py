from pathlib import Path
import numpy as np,json
from sklearn.svm import SVC
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
root=Path(__file__).resolve().parents[1]
def data(k):
    with np.load(root/'work'/f'probe_{k}.npz') as z:
        return normalize(z['x'].astype(float)),z['y']
x,y=data('train')
model=SVC(C=10,gamma=2,class_weight='balanced',decision_function_shape='ovo').fit(x,y)
c=model.classes_
pairs=np.array([(i,j) for i in range(len(c)) for j in range(i+1,len(c))])
a=np.zeros((len(pairs),len(model.support_)))
edges=np.r_[0,model.n_support_.cumsum()]
for k,(i,j) in enumerate(pairs):
    for idx,row in [(i,j-1),(j,i)]:
        sl=slice(edges[idx],edges[idx+1])
        a[k,sl]=model.dual_coef_[row,sl]
pack=dict(classes=c,pairs=pairs,weights=a,intercept=model.intercept_,vectors=model.support_vectors_,gamma=model._gamma)
np.savez(root/'models/rice_classifier_robust/kernel.npz',**pack)
result={}
with threadpool_limits(3):
    for part in ['dev','test','internal']:
        xx,yy=data(part)
        kernel=np.exp(-model._gamma*np.maximum(2-2*xx@pack['vectors'].T,0))
        scores=kernel@a.T+model.intercept_
        assert np.allclose(scores[:10],model.decision_function(xx[:10]))
        votes=(scores>0).astype(int)@np.eye(len(c))[pairs[:,0]]+(scores<=0).astype(int)@np.eye(len(c))[pairs[:,1]]
        pred=c[votes.argmax(1)]
        known=np.isin(yy,['blast','brown_spot','healthy','sheath_blight','leaf_smut','tungro'])
        result[part]=dict(total=len(yy),correct=int((pred==yy).sum()),known_correct=int(((pred==yy)&known).sum()),false_healthy=int(((pred=='healthy')&(yy!='healthy')).sum()),per_class={k:[int(((pred==k)&(yy==k)).sum()),int((yy==k).sum())] for k in c})
        print(part,result[part],flush=True)
(root/'reports/ricey_robust/kernel.json').write_text(json.dumps(result,indent=2))

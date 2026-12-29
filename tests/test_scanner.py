from backend.app import format_matches,app
from backend import advice
from fastapi.testclient import TestClient
from PIL import Image
from io import BytesIO
import pytest

@pytest.mark.parametrize('key',list(advice.load_advice()))
def test_weak_match_has_no_diagnosis(key):
    data=format_matches(dict(name=key,matches=[key],passed_filter=False),dict(disease_key=None))
    assert data['status']=='review' and data['disease_key'] is None
    assert data['matches'][0]['guide']['cause_te']
    assert (advice.ROOT/'frontend/audio'/f'{key}.wav').stat().st_size>44000

def test_no_forced_healthy():
    assert format_matches(dict(name='healthy',matches=['healthy'],passed_filter=True),{})['status']=='review'

def test_bad_uploads():
    client=TestClient(app)
    for raw,crop in [(b'broken','rice'),(b'broken','cotton')]:
        response=client.post('/predict',files={'file':('image.jpg',raw)},data={'crop':crop})
        assert response.status_code==400 and response.json()['footer_te']
    for color in ('white','black','green'):
        f=BytesIO()
        Image.new('RGB',(256,256),color).save(f,'PNG')
        out=client.post('/predict',files={'file':('image.png',f.getvalue())},data={'experimental':'true'}).json()
        assert out['status'] in ('non_rice','blurry_or_dark') and out['footer_en']
    assert client.get('/weather?lat=100&lon=80').status_code==422

def test_kernel_ranking_requires_agreement():
    import numpy as np
    from backend.experimental import rank_matches
    probe = dict(classes=np.array(['blast','healthy','hispa']),
                 vectors=np.eye(2),gamma=2,pairs=np.array([[0,1],[0,2],[1,2]]),
                 weights=np.zeros((3,2)),intercept=np.array([1.,1.,-1.]))
    vector=np.array([1.,0.])
    assert rank_matches('blast',True,vector,probe)['matches']==['blast','hispa','healthy']
    assert rank_matches('blast',True,vector,probe)['passed_filter']
    assert not rank_matches('hispa',True,vector,probe)['passed_filter']
    assert not rank_matches('blast',False,vector,probe)['passed_filter']

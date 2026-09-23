from fastapi.testclient import TestClient
from backend.main import app
client = TestClient(app)

def test_health():
    r = client.get('/health')
    assert r.status_code == 200
    assert r.json()['status'] == 'ok'

def test_text_validation():
    r = client.post('/predict/text', json={'text':''})
    assert r.status_code == 422

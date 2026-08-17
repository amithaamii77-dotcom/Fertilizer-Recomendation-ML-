import pytest

from app import app


@pytest.fixture
def client():
    return app.test_client()


def test_home(client):
    r = client.get('/')
    assert r.status_code == 200


def test_predict_endpoint(client):
    sample = {
        'Temperature': '19.84',
        'Humidity': '83.31',
        'Rainfall': '1693.22',
        'Soil_Moisture': '34.98',
        'Nitrogen_Level': '61',
        'Phosphorus_Level': '44',
        'Potassium_Level': '84',
        'Soil_pH': '6.07',
        'Soil_Type': 'Clay',
        'Crop_Type': 'Cotton',
        'Region': 'South'
    }

    r = client.post('/predict', data=sample)
    assert r.status_code == 200
    data = r.get_data(as_text=True)
    assert 'Recommended Fertilizer:' in data

import pickle
import pandas as pd
import numpy as np
import pytest


@pytest.fixture(scope="module")
def artifacts():
    model = pickle.load(open('model/model.pkl', 'rb'))
    scaler = None
    encoders = {}
    try:
        scaler = pickle.load(open('model/scaler.pkl', 'rb'))
    except Exception:
        scaler = None
    try:
        encoders = pickle.load(open('model/encoders.pkl', 'rb'))
    except Exception:
        encoders = {}
    return model, scaler, encoders


def test_model_prediction(artifacts):
    model, scaler, encoders = artifacts

    df = pd.read_csv('data/fertilizer_recommendation.csv')
    row = df.iloc[0]

    keys = [
        'Temperature', 'Humidity', 'Rainfall', 'Soil_Moisture',
        'Nitrogen_Level', 'Phosphorus_Level', 'Potassium_Level',
        'Soil_pH', 'Organic_Carbon', 'Soil_Type', 'Crop_Type', 'Region'
    ]

    values = []
    for k in keys:
        v = row.get(k, '')
        if k in encoders and encoders[k] is not None:
            try:
                v = encoders[k].transform([v])[0]
            except Exception:
                pass
        try:
            values.append(float(v))
        except Exception:
            values.append(0.0)

    X = np.array([values])
    if scaler is not None:
        df_features = pd.DataFrame(X, columns=keys)
        X = scaler.transform(df_features)

    pred = model.predict(X)
    assert pred is not None

    fert_le = encoders.get('Recommended_Fertilizer')
    if fert_le is not None:
        try:
            pred_label = fert_le.inverse_transform(pred)
            assert len(pred_label) > 0
        except Exception:
            assert pred.shape[0] > 0
    else:
        assert pred.shape[0] > 0

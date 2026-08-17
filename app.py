from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load trained model, scaler and encoders
model = pickle.load(open("model/model.pkl", "rb"))
try:
    scaler = pickle.load(open("model/scaler.pkl", "rb"))
except Exception:
    scaler = None
try:
    encoders = pickle.load(open("model/encoders.pkl", "rb"))
except Exception:
    encoders = {}

# Load dataset options for dropdowns
try:
    df = pd.read_csv("data/fertilizer_recommendation.csv")
    soil_options = sorted(df['Soil_Type'].dropna().unique().tolist()) if 'Soil_Type' in df.columns else []
    crop_options = sorted(df['Crop_Type'].dropna().unique().tolist()) if 'Crop_Type' in df.columns else []
    region_options = sorted(df['Region'].dropna().unique().tolist()) if 'Region' in df.columns else []
except Exception:
    soil_options = []
    crop_options = []
    region_options = []


@app.route('/')
def home():
    return render_template('index.html', soil_options=soil_options, crop_options=crop_options, region_options=region_options)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Feature order must match training
        keys = [
            'Temperature', 'Humidity', 'Rainfall', 'Soil_Moisture',
            'Nitrogen_Level', 'Phosphorus_Level', 'Potassium_Level',
            'Soil_pH', 'Organic_Carbon', 'Soil_Type', 'Crop_Type', 'Region'
        ]

        form = request.form.to_dict()
        values = []

        for k in keys:
            v = form.get(k, '')
            # handle categorical columns if encoders exist
            if k in encoders and encoders[k] is not None:
                try:
                    v = encoders[k].transform([v])[0]
                except Exception:
                    # if user provided numeric code already
                    v = float(v) if v != '' else 0.0
            else:
                v = float(v) if v != '' else 0.0
            values.append(v)

        features = np.array([values], dtype=float)

        # apply scaler if available — pass DataFrame with column names
        if scaler is not None:
            df_features = pd.DataFrame(features, columns=keys)
            features = scaler.transform(df_features)

        pred_encoded = model.predict(features)

        # try to get prediction confidence if available
        confidence = None
        if hasattr(model, 'predict_proba'):
            try:
                probs = model.predict_proba(features)
                confidence = float(probs.max())
            except Exception:
                confidence = None

        # convert back to fertilizer label if encoder present
        fert_le = encoders.get('Recommended_Fertilizer')
        if fert_le is not None:
            try:
                prediction = fert_le.inverse_transform(pred_encoded)
            except Exception:
                prediction = pred_encoded
        else:
            prediction = pred_encoded

        if confidence is not None:
            pred_text = f"Recommended Fertilizer: {prediction[0]} (confidence: {confidence*100:.1f}%)"
        else:
            pred_text = f"Recommended Fertilizer: {prediction[0]}"

        return render_template(
            'index.html',
            prediction_text=pred_text,
            soil_options=soil_options,
            crop_options=crop_options,
            region_options=region_options,
        )

    except Exception:
        return render_template(
            'index.html',
            prediction_text="Please enter valid values",
            soil_options=soil_options,
            crop_options=crop_options,
            region_options=region_options,
        )


if __name__ == "__main__":
    app.run(debug=True)
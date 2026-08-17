import pandas as pd
import pickle
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

# -------------------------------------------------
# LOAD DATASET
# -------------------------------------------------

data = pd.read_csv("data/fertilizer_recommendation.csv")

print("Dataset Loaded Successfully!")

# -------------------------------------------------
# DATA CLEANING
# -------------------------------------------------
# Remove duplicates
data = data.drop_duplicates()

# Remove missing values
data = data.dropna()

print("Data Cleaned!")

# -------------------------------------------------
# LABEL ENCODING
# -------------------------------------------------

label_encoders = {}

categorical_columns = [
    'Soil_Type',
    'Crop_Type',
    'Region',
    'Recommended_Fertilizer'
]

for column in categorical_columns:

    if column in data.columns:

        le = LabelEncoder()

        data[column] = le.fit_transform(data[column])

        label_encoders[column] = le

print("Encoding Completed!")

# -------------------------------------------------
# FEATURES AND TARGET
# -------------------------------------------------

feature_columns = [
    'Temperature',
    'Humidity',
    'Rainfall',
    'Soil_Moisture',
    'Nitrogen_Level',
    'Phosphorus_Level',
    'Potassium_Level',
    'Soil_pH',
    'Organic_Carbon',
    'Soil_Type',
    'Crop_Type',
    'Region'
]

# Keep only columns present in dataset
feature_columns = [col for col in feature_columns if col in data.columns]

X = data[feature_columns]

y = data['Recommended_Fertilizer']

print("Features Selected!")

# -------------------------------------------------
# FEATURE SCALING
# -------------------------------------------------

scaler = StandardScaler()

X = scaler.fit_transform(X)

print("Feature Scaling Completed!")

# -------------------------------------------------
# TRAIN TEST SPLIT
# -------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train Test Split Done!")

# -------------------------------------------------
# RANDOM FOREST MODEL
# -------------------------------------------------

rf_model = RandomForestClassifier(

    n_estimators=300,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42

)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)

print("\nRandom Forest Accuracy:", rf_accuracy)

# -------------------------------------------------
# KNN MODEL
# -------------------------------------------------

knn_model = KNeighborsClassifier(
    n_neighbors=5
)

knn_model.fit(X_train, y_train)

knn_pred = knn_model.predict(X_test)

knn_accuracy = accuracy_score(y_test, knn_pred)

print("KNN Accuracy:", knn_accuracy)

# -------------------------------------------------
# SAVE BEST MODEL
# -------------------------------------------------

pickle.dump(rf_model, open("model/model.pkl", "wb"))

pickle.dump(scaler, open("model/scaler.pkl", "wb"))

pickle.dump(label_encoders, open("model/encoders.pkl", "wb"))

# Also save individual encoders for convenience in the web app
name_map = {
    'Soil_Type': 'soil_encoder',
    'Crop_Type': 'crop_encoder',
    'Region': 'region_encoder',
    'Recommended_Fertilizer': 'fert_encoder'
}
for col, le in label_encoders.items():
    try:
        fname = name_map.get(col, col.lower() + '_encoder') + '.pkl'
        pickle.dump(le, open(f"model/{fname}", "wb"))
    except Exception:
        pass

print("\nModel Saved Successfully!")

# -------------------------------------------------
# CLASSIFICATION REPORT
# -------------------------------------------------

print("\nClassification Report:\n")

print(classification_report(y_test, rf_pred))

# -------------------------------------------------
# CONFUSION MATRIX
# -------------------------------------------------

cm = confusion_matrix(y_test, rf_pred)

plt.figure(figsize=(8, 6))

plt.imshow(cm)

plt.title("Confusion Matrix")

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.colorbar()

plt.show()

# -------------------------------------------------
# ACCURACY COMPARISON GRAPH
# -------------------------------------------------

algorithms = ['KNN', 'Random Forest']

accuracy_scores = [
    knn_accuracy * 100,
    rf_accuracy * 100
]

plt.figure(figsize=(6, 5))

plt.bar(algorithms, accuracy_scores)

plt.xlabel("Algorithms")

plt.ylabel("Accuracy (%)")

plt.title("Model Accuracy Comparison")

plt.show()

# -------------------------------------------------
# FEATURE IMPORTANCE GRAPH
# -------------------------------------------------

importance = rf_model.feature_importances_

plt.figure(figsize=(10, 5))

plt.bar(feature_columns, importance)

plt.xticks(rotation=45)

plt.xlabel("Features")

plt.ylabel("Importance")

plt.title("Feature Importance")

plt.tight_layout()

plt.show()

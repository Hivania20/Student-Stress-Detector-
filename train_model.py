# train_model.py
import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

DATA_PATH = "StressLevelDataset.csv"
MODEL_PATH = "stress_model.pkl"
SCALER_PATH = "scaler.pkl"
LE_PATH = "label_encoder.pkl"
FEATURES_PATH = "feature_columns.pkl"

# fitur yang diharapkan — pastikan sesuai dengan UI
FEATURES = [
    "anxiety_level","self_esteem","mental_health_history","depression",
    "headache","blood_pressure","sleep_quality","breathing_problem",
    "noise_level","living_conditions","safety","basic_needs",
    "academic_performance","study_load","teacher_student_relationship",
    "future_career_concerns","social_support","peer_pressure",
    "extracurricular_activities","bullying"
]

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset tidak ditemukan: {DATA_PATH}. Jalankan generate_sample_data.py atau sediakan dataset.")

# Load
df = pd.read_csv(DATA_PATH)

# cek kolom
missing = [c for c in FEATURES + ["stress_level"] if c not in df.columns]
if missing:
    raise ValueError(f"Dataset tidak lengkap, kolom hilang: {missing}")

X = df[FEATURES]
y = df["stress_level"]

# encode target
le = LabelEncoder()
y_enc = le.fit_transform(y)

# scaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_enc, test_size=0.2, random_state=42)

# train
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# eval
y_pred = model.predict(X_test)
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=list(le.classes_)))

# simpan
joblib.dump(model, MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)
joblib.dump(le, LE_PATH)
joblib.dump(FEATURES, FEATURES_PATH)
print("✅ Model, scaler, label encoder, dan feature list tersimpan.")

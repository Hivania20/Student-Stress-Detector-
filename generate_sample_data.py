# generate_sample_data.py
import pandas as pd
import numpy as np

FEATURES = [
    "anxiety_level","self_esteem","mental_health_history","depression",
    "headache","blood_pressure","sleep_quality","breathing_problem",
    "noise_level","living_conditions","safety","basic_needs",
    "academic_performance","study_load","teacher_student_relationship",
    "future_career_concerns","social_support","peer_pressure",
    "extracurricular_activities","bullying"
]

def make_sample(n=500, out="StressLevelDataset.csv"):
    rng = np.random.RandomState(42)
    data = {}
    for f in FEATURES:
        if f in ["mental_health_history","breathing_problem","bullying"]:
            data[f] = rng.randint(0,2,size=n)
        elif f == "blood_pressure":
            data[f] = rng.randint(90,160,size=n)
        else:
            data[f] = rng.randint(0,11,size=n)  # 0-10 scale
    # label simple rule: if anxiety+depression+study_load high => Distress
    score = data["anxiety_level"] + data["depression"] + data["study_load"]
    labels = []
    for s in score:
        if s >= 22:
            labels.append("Distress")
        elif s >= 12:
            labels.append("Eustress")
        else:
            labels.append("No Stress")
    data["stress_level"] = labels
    df = pd.DataFrame(data)
    df.to_csv(out, index=False)
    print(f"Sample dataset dibuat: {out} ({n} baris)")

if __name__ == "__main__":
    make_sample()

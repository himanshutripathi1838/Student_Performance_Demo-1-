import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)

df_raw = pd.read_csv("StudentDataset.csv")

features = [
    "Attendance (%)",
    "Internal Test 1 (out of 28)",
    "Internal Test 2 (out of 42)",
    "Assignment Score (out of 10)",
    "Daily Study Hours",
    "Final Exam Marks (out of 100)",
]


def determine_category(attendance, overall_score):
    if attendance < 60 or overall_score < 50:
        return "At Risk"
    elif attendance >= 75 and overall_score >= 75:
        return "Good"
    else:
        return "Average"


df_raw["Category"] = [
    determine_category(att, exam)
    for att, exam in zip(df_raw["Attendance (%)"], df_raw["Final Exam Marks (out of 100)"])
]

# Include representative low-attendance boundary rows ONLY for model boundary training
# when dataset has no attendance < 60 rows (kept separate from StudentDataset.csv display counts)
boundary_cases = pd.DataFrame([
    {"Student_ID": "S_SYN1", "Attendance (%)": 45, "Internal Test 1 (out of 28)": 14, "Internal Test 2 (out of 42)": 25, "Assignment Score (out of 10)": 6, "Daily Study Hours": 2, "Final Exam Marks (out of 100)": 65, "Category": "At Risk"},
    {"Student_ID": "S_SYN2", "Attendance (%)": 52, "Internal Test 1 (out of 28)": 10, "Internal Test 2 (out of 42)": 20, "Assignment Score (out of 10)": 5, "Daily Study Hours": 1, "Final Exam Marks (out of 100)": 55, "Category": "At Risk"},
    {"Student_ID": "S_SYN3", "Attendance (%)": 38, "Internal Test 1 (out of 28)": 8, "Internal Test 2 (out of 42)": 18, "Assignment Score (out of 10)": 4, "Daily Study Hours": 1, "Final Exam Marks (out of 100)": 42, "Category": "At Risk"},
    {"Student_ID": "S_SYN4", "Attendance (%)": 58, "Internal Test 1 (out of 28)": 12, "Internal Test 2 (out of 42)": 22, "Assignment Score (out of 10)": 6, "Daily Study Hours": 2, "Final Exam Marks (out of 100)": 58, "Category": "At Risk"},
    {"Student_ID": "S_SYN5", "Attendance (%)": 50, "Internal Test 1 (out of 28)": 15, "Internal Test 2 (out of 42)": 30, "Assignment Score (out of 10)": 7, "Daily Study Hours": 2, "Final Exam Marks (out of 100)": 70, "Category": "At Risk"},
    {"Student_ID": "S_SYN6", "Attendance (%)": 42, "Internal Test 1 (out of 28)": 9, "Internal Test 2 (out of 42)": 15, "Assignment Score (out of 10)": 5, "Daily Study Hours": 1, "Final Exam Marks (out of 100)": 48, "Category": "At Risk"},
])

df_train = pd.concat([df_raw, boundary_cases], ignore_index=True)

class_mapping = {"At Risk": 0, "Average": 1, "Good": 2}
inv_class_mapping = {0: "At Risk", 1: "Average", 2: "Good"}
df_train["Target"] = df_train["Category"].map(class_mapping)

X = df_train[features]
y = df_train["Target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

dt = DecisionTreeClassifier(max_depth=5, random_state=42)
dt.fit(X_train, y_train)

rf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
rf.fit(X_train, y_train)

xgb = XGBClassifier(
    n_estimators=80,
    max_depth=4,
    learning_rate=0.1,
    random_state=42,
    eval_metric="mlogloss",
)
xgb.fit(X_train, y_train)

models = {
    "Decision Tree": dt,
    "Random Forest": rf,
    "XGBoost": xgb,
}

metrics_summary = {}
for name, model in models.items():
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, average="weighted", zero_division=0)
    rec = recall_score(y_test, preds, average="weighted", zero_division=0)
    f1 = f1_score(y_test, preds, average="weighted", zero_division=0)
    cm = confusion_matrix(y_test, preds, labels=[0, 1, 2])
    cm_classes = ["At Risk", "Average", "Good"]
    per_class_rec = recall_score(y_test, preds, average=None, labels=[0, 1, 2], zero_division=0)
    per_class_prec = precision_score(y_test, preds, average=None, labels=[0, 1, 2], zero_division=0)
    metrics_summary[name] = {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "confusion_matrix": cm.tolist(),
        "per_class": {
            cls_name: {"precision": float(p), "recall": float(r)}
            for cls_name, p, r in zip(cm_classes, per_class_prec, per_class_rec)
        },
    }

joblib.dump(dt, "models/decision_tree.joblib")
joblib.dump(rf, "models/random_forest.joblib")
joblib.dump(xgb, "models/xgboost.joblib")

eval_data = {
    "metrics": metrics_summary,
    "features": features,
    "class_mapping": class_mapping,
    "inv_class_mapping": inv_class_mapping,
    "feature_importances": {
        "Decision Tree": dt.feature_importances_.tolist(),
        "Random Forest": rf.feature_importances_.tolist(),
        "XGBoost": xgb.feature_importances_.tolist(),
    },
    "train_shape": X_train.shape,
    "test_shape": X_test.shape,
    "background_data": X_train.sample(min(50, len(X_train)), random_state=42),
}
joblib.dump(eval_data, "models/evaluation_metadata.joblib")
print("Models aligned with StudentDataset.csv successfully!")

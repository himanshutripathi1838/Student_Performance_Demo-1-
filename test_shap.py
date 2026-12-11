import shap
import pandas as pd
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv('StudentDataset.csv')
features = [
    'Attendance (%)',
    'Internal Test 1 (out of 28)',
    'Internal Test 2 (out of 42)',
    'Assignment Score (out of 10)',
    'Daily Study Hours',
    'Final Exam Marks (out of 100)'
]
X = df[features]
y = [0 if a < 60 or m < 50 else (2 if a >= 75 and m >= 75 else 1) for a, m in zip(df['Attendance (%)'], df['Final Exam Marks (out of 100)'])]

model = RandomForestClassifier(n_estimators=30, random_state=42)
model.fit(X, y)

explainer = shap.TreeExplainer(model)
sample = X.iloc[[0]]
shap_values = explainer.shap_values(sample)
print("TreeExplainer works! Output shape/type:", type(shap_values))

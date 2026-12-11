import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

df = pd.read_csv('StudentDataset.csv')

# Feature columns
feature_cols = [
    'Attendance (%)',
    'Internal Test 1 (out of 28)',
    'Internal Test 2 (out of 42)',
    'Assignment Score (out of 10)',
    'Daily Study Hours',
    'Final Exam Marks (out of 100)'
]

# Let's see the target rule:
# "At Risk: attendance < 60 OR overall < 50
#  Good: attendance >= 75 AND overall >= 75
#  Average: everything else"
#
# Let's test with overall = Final Exam Marks (out of 100)
def compute_target(row):
    att = row['Attendance (%)']
    overall = row['Final Exam Marks (out of 100)']
    if att < 60 or overall < 50:
        return 'At Risk'
    elif att >= 75 and overall >= 75:
        return 'Good'
    else:
        return 'Average'

df['Target'] = df.apply(compute_target, axis=1)
print("Target counts:")
print(df['Target'].value_counts())

X = df[feature_cols]
# Map targets to numeric for XGBoost
target_map = {'At Risk': 0, 'Average': 1, 'Good': 2}
inv_target_map = {0: 'At Risk', 1: 'Average', 2: 'Good'}
y = df['Target'].map(target_map)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y if min(df['Target'].value_counts()) >= 2 else None)

dt = DecisionTreeClassifier(max_depth=4, random_state=42)
dt.fit(X_train, y_train)

rf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
rf.fit(X_train, y_train)

xgb = XGBClassifier(n_estimators=50, max_depth=3, random_state=42, eval_metric='mlogloss')
xgb.fit(X_train, y_train)

for name, model in [('Decision Tree', dt), ('Random Forest', rf), ('XGBoost', xgb)]:
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"\n{name} Accuracy: {acc:.4f}")
    print(classification_report(y_test, preds, zero_division=0))

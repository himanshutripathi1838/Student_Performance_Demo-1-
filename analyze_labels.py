import pandas as pd
import numpy as np

df = pd.read_csv('StudentDataset.csv')

# Let's inspect different definitions of overall:
# Def 1: overall = Final Exam Marks (out of 100)
overall_exam = df['Final Exam Marks (out of 100)']

# Def 2: internal total percentage = (Internal 1 + Internal 2 + Assignment) / 80 * 100
internal_total = df['Internal Test 1 (out of 28)'] + df['Internal Test 2 (out of 42)'] + df['Assignment Score (out of 10)']
internal_pct = (internal_total / 80.0) * 100.0

# Def 3: combined total: internal (80) + exam (100) = 180 total -> / 180 * 100
combined_pct = (internal_total + df['Final Exam Marks (out of 100)']) / 180.0 * 100.0

def get_status(att, overall):
    if att < 60 or overall < 50:
        return 'At Risk'
    elif att >= 75 and overall >= 75:
        return 'Good'
    else:
        return 'Average'

for name, s in [('Exam Marks', overall_exam), ('Internal Pct', internal_pct), ('Combined Pct', combined_pct)]:
    labels = [get_status(a, o) for a, o in zip(df['Attendance (%)'], s)]
    print(f"\n--- Distribution for overall = {name} ---")
    vc = pd.Series(labels).value_counts()
    print(vc)

# Also check min/max attendance
print("\nAttendance min/max:", df['Attendance (%)'].min(), df['Attendance (%)'].max())
print("Final Exam min/max:", df['Final Exam Marks (out of 100)'].min(), df['Final Exam Marks (out of 100)'].max())

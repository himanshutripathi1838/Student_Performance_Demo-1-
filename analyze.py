import pandas as pd
import numpy as np

df = pd.read_csv('StudentDataset.csv')
print("Columns:", df.columns.tolist())
print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

# Let's inspect column names and values:
# Student_ID, Attendance (%), Internal Test 1 (out of 28), Internal Test 2 (out of 42), Assignment Score (out of 10), Daily Study Hours, Final Exam Marks (out of 100)
# Note that in the prompt:
# Input fields: Student_ID, Attendance (%), Internal Test 1 (out of 28), Internal Test 2 (out of 42), Assignment Score (out of 10), Daily Study Hours, Previous Exam Marks (out of 100)
# Notice in CSV it has "Final Exam Marks (out of 100)" which corresponds to exam marks or past marks.
# Let's see how "overall" is calculated or what values exist.
# Is overall the Final Exam Marks, or is overall a combination (Internal Test 1 + Internal Test 2 + Assignment Score = 28+42+10 = 80)?
# Or is overall = (Internal 1 + Internal 2 + Assignment) / 80 * 100 or Final Exam Marks?
# Let's check both possibilities.

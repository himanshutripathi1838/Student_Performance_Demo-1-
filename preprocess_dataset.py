import csv
import os
import pandas as pd

from backend.security import anonymize_student_code

RAW_PATH = r"C:\Users\singh\.gemini\antigravity\brain\16f95e3a-6f7c-4ac8-9c9b-a2c01ae49bd8\scratch\raw_marks.csv"
OUT_PATH = os.path.join(os.path.dirname(__file__), "StudentDataset.csv")


def anonymize_enrollment(enrollment: str) -> str:
    """Deterministically anonymise college enrollment number using keyed HMAC-SHA-256 (128-bit)."""
    return anonymize_student_code(enrollment)


def preprocess():
    with open(RAW_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    # 1. Extract Sem 3 Percentages (Previous Exam Marks baseline)
    sem3_pct = {}
    for r in rows[9:34]:
        if len(r) > 18 and r[1].strip():
            sem3_pct[r[1].strip()] = float(r[18])

    # 2. Extract Sem 4 Consolidated Percentages
    sem4_pct = {}
    for r in rows[215:237]:
        if len(r) > 23 and r[1].strip():
            sem4_pct[r[1].strip()] = round(float(r[23]), 1)

    # 3. Extract clean subject-level records from Sem 4 theory+practical sheets
    # (AL-402, AL-403, AL-404, AL-405 all have full attendance, MST-I, MST-II, Assignments, Practicals)
    subjects = [
        ("AL-402", 75),
        ("AL-403", 103),
        ("AL-404", 131),
        ("AL-405", 159),
    ]

    clean_records = []
    for subj_code, header_idx in subjects:
        for r in rows[header_idx + 1 : header_idx + 23]:
            enr = r[1].strip()
            if not enr:
                continue

            mst1 = float(r[2])            # Internal Test 1 (out of 28)
            mst2 = float(r[3])            # Internal Test 2 (out of 42)
            avg_mst = float(r[4])         # Average MST (out of 20)
            tw_assn = float(r[11])        # Assignment Score (out of 10)
            termwork = float(r[14])       # Practical Termwork (out of 20)
            end_viva = float(r[15])       # End Viva (out of 30)
            att_norm = float(r[18])       # Normalised Attendance (%)

            practical_total = round(termwork + end_viva, 1)  # out of 50
            # Subject Total out of 80: avg_mst (20) + tw_assn (10) + termwork (20) + end_viva (30)
            subject_pct = round(((avg_mst + tw_assn + termwork + end_viva) / 80.0) * 100.0, 1)
            prev_sem = round(sem3_pct.get(enr, sem4_pct.get(enr, subject_pct)), 1)

            anon_base = anonymize_enrollment(enr)
            record_id = f"{anon_base}-{subj_code.replace('-', '')}"

            clean_records.append({
                "Student_ID": record_id,
                "Student_Anon": anon_base,
                "Subject": subj_code,
                "Attendance (%)": round(max(0.0, min(100.0, att_norm)), 1),
                "Internal Test 1 (out of 28)": round(mst1, 1),
                "Internal Test 2 (out of 42)": round(mst2, 1),
                "Assignment Score (out of 10)": round(tw_assn, 1),
                "Practical Marks (out of 50)": practical_total,
                "Previous Exam Marks (out of 100)": prev_sem,
                "Final Exam Marks (out of 100)": subject_pct,
            })

    df = pd.DataFrame(clean_records)
    # Remove any duplicate records or invalid missing values
    df = df.drop_duplicates(subset=["Student_ID"]).dropna().reset_index(drop=True)
    df.to_csv(OUT_PATH, index=False)

    print(f"Saved cleaned dataset to {OUT_PATH}")
    print(f"Shape: {df.shape}")
    print("Nulls:", df.isnull().sum().to_dict())
    print("\nSummary statistics:")
    print(df.describe().round(2))

    # Print category counts under project rules
    cats = [
        "At Risk" if (a < 60 or f < 50) else ("Good" if (a >= 75 and f >= 75) else "Average")
        for a, f in zip(df["Attendance (%)"], df["Final Exam Marks (out of 100)"])
    ]
    print("\nCategory distribution (Attendance < 60 OR Overall < 50 -> At Risk; >= 75 & >= 75 -> Good):")
    print(pd.Series(cats).value_counts())


if __name__ == "__main__":
    preprocess()

"""Read-only executive aggregates for already authorized academic records."""
import pandas as pd

def executive_metrics(records, interventions):
    def summarize(frame):
        if frame.empty:
            return {"students": 0, "risk": 0, "attendance": None}
        ids = frame['student_pk']
        attendance = pd.to_numeric(frame['attendance'], errors='coerce')
        attendance = attendance[attendance.between(0, 100)]
        return {"students": int(ids.nunique()),
                "risk": int(ids[frame['category'].eq('At Risk')].nunique()),
                "attendance": float(attendance.mean()) if not attendance.empty else None}
    result = summarize(records)
    result['open_cases'] = int(interventions['status'].isin(['Open','In Progress','Pending']).sum()) if 'status' in interventions else 0
    rows = []
    if not records.empty:
        for dept, frame in records.groupby('department_name', dropna=False):
            m = summarize(frame)
            rows.append({'Department': dept, 'Evaluated students': m['students'], 'At-risk students': m['risk'], 'Evaluated records': len(frame), 'Mean attendance (%)': m['attendance']})
    return result, pd.DataFrame(rows)

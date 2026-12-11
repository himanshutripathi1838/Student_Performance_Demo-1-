def assess_student(
    attendance,
    internal_1,
    internal_2,
    assignment,
    previous_marks,
    practical,
    previous_backlogs
):
    # Weighted academic score
    score = (
        (attendance / 100) * 15
        + (internal_1 / 28) * 15
        + (internal_2 / 42) * 20
        + (assignment / 10) * 10
        + (previous_marks / 70) * 25
        + (practical / 20) * 15
    )

    # Performance category
    if score >= 75:
        category = "Good"
    elif score >= 60:
        category = "Average"
    else:
        category = "At Risk"

    # Identify academic improvement areas
    reasons = []

    if attendance < 75:
        reasons.append("Low attendance")

    if internal_1 / 28 < 0.60:
        reasons.append("Low Internal Test 1 marks")

    if internal_2 / 42 < 0.60:
        reasons.append("Low Internal Test 2 marks")

    if assignment / 10 < 0.60:
        reasons.append("Low assignment score")

    if practical / 20 < 0.60:
        reasons.append("Low practical marks")

    if previous_marks / 70 < 0.60:
        reasons.append("Weak previous exam performance")

    if previous_backlogs > 0:
        reasons.append("Previous backlogs")

    reason = ", ".join(reasons) if reasons else "No major risk identified"

    if category == "Good":
        recovery = "Maintain consistent academic performance"
    elif category == "Average":
        recovery = "Improve weak subjects and practice regularly"
    else:
        recovery = "Faculty mentoring and targeted academic support"

    return category, round(score, 2), reason, recovery
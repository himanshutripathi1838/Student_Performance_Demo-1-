import React, { useEffect, useState } from 'react'
import { apiRequest } from '../api'
import CategoryChip from './CategoryChip'

export default function PredictPage({ token, user }) {
  const [studentsList, setStudentsList] = useState([])
  const [selectedPreset, setSelectedPreset] = useState('')
  const [studentId, setStudentId] = useState(user.linked_student_id || 'S-0A70-AL402')
  const [attendance, setAttendance] = useState('53.1')
  const [internal1, setInternal1] = useState('9')
  const [internal2, setInternal2] = useState('16')
  const [assignment, setAssignment] = useState('7')
  const [practical, setPractical] = useState('25')
  const [prevExam, setPrevExam] = useState('62')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    let active = true
    async function init() {
      if (user.role === 'admin' || user.role === 'faculty') {
        try {
          const data = await apiRequest('/students', { token })
          if (active) setStudentsList(data.students || [])
        } catch {
          // ignore preset fetch error
        }
      }
      try {
        const res = await apiRequest('/predict', {
          method: 'POST',
          token,
          body: {
            student_id: user.linked_student_id || 'S-0A70-AL402',
            attendance: 53.1,
            internal_1: 9,
            internal_2: 16,
            assignment: 7,
            practical: 25,
            prev_exam_marks: 62,
            save: false,
          },
        })
        if (active) setResult(res)
      } catch {
        // ignore initial preview error
      }
    }
    init()
    return () => {
      active = false
    }
  }, [token, user.role, user.linked_student_id])

  function handlePresetChange(sid) {
    setSelectedPreset(sid)
    const found = studentsList.find((s) => s.student_id === sid)
    if (found) {
      setStudentId(found.student_id)
      setAttendance(String(found.attendance))
      setInternal1(String(found.internal_1))
      setInternal2(String(found.internal_2))
      setAssignment(String(found.assignment))
      setPractical(String(found.practical))
      setPrevExam(String(found.prev_exam_marks))
    }
  }

  function validateInputs() {
    if (!studentId.trim()) return 'Student ID (anonymised) is required.'
    const checks = [
      { val: attendance, min: 0, max: 100, label: 'Attendance (%)' },
      { val: internal1, min: 0, max: 28, label: 'Internal Test 1 (out of 28)' },
      { val: internal2, min: 0, max: 42, label: 'Internal Test 2 (out of 42)' },
      { val: assignment, min: 0, max: 10, label: 'Assignments score (out of 10)' },
      { val: practical, min: 0, max: 50, label: 'Practical marks (out of 50)' },
      { val: prevExam, min: 0, max: 100, label: 'Previous Exam Marks (out of 100)' },
    ]
    for (const c of checks) {
      if (String(c.val).trim() === '') return `${c.label} cannot be empty.`
      const num = Number(c.val)
      if (Number.isNaN(num) || num < c.min || num > c.max) {
        return `${c.label} must be between ${c.min} and ${c.max}.`
      }
    }
    return ''
  }

  async function handlePredict(e) {
    e.preventDefault()
    const validationErr = validateInputs()
    if (validationErr) {
      setError(validationErr)
      return
    }
    setError('')
    setLoading(true)
    try {
      const data = await apiRequest('/predict', {
        method: 'POST',
        token,
        body: {
          student_id: studentId.trim(),
          attendance: Number(attendance),
          internal_1: Number(internal1),
          internal_2: Number(internal2),
          assignment: Number(assignment),
          practical: Number(practical),
          prev_exam_marks: Number(prevExam),
          save: true,
        },
      })
      setStudentId(data.student_id)
      setResult(data)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  function getBarColor(status) {
    if (status === 'low') return '#B91C1C'
    if (status === 'good') return '#2DD4A0'
    return '#F5B731'
  }

  return (
    <div>
      <div className="page-header">
        <h1 className="page-title">Predict student performance</h1>
        <p className="page-subtitle">
          Enter pre-exam details to get an early estimate. Estimates only; the teacher makes the final decision.
        </p>
      </div>

      <div className="grid-2">
        <div className="card">
          <h2 className="card-title">Student details</h2>

          {studentsList.length > 0 && (
            <div className="field">
              <label htmlFor="preset-select">Load student record from cleaned dataset</label>
              <select
                id="preset-select"
                value={selectedPreset}
                onChange={(e) => handlePresetChange(e.target.value)}
              >
                <option value="">-- Custom entry --</option>
                {studentsList.map((s) => (
                  <option key={s.student_id} value={s.student_id}>
                    {s.student_id} ({s.subject} - {s.category} - Att {s.attendance}%)
                  </option>
                ))}
              </select>
            </div>
          )}

          {error && <div className="error-box">{error}</div>}

          <form onSubmit={handlePredict}>
            <div className="field">
              <label htmlFor="student-id">Student ID (anonymised)</label>
              <input
                id="student-id"
                type="text"
                value={studentId}
                onChange={(e) => setStudentId(e.target.value)}
                placeholder="e.g. S-0A70-AL402"
                disabled={user.role === 'student'}
              />
            </div>

            <div className="form-grid-2">
              <div className="field">
                <label htmlFor="attendance">Attendance (%)</label>
                <input
                  id="attendance"
                  type="number"
                  step="0.1"
                  value={attendance}
                  onChange={(e) => setAttendance(e.target.value)}
                  placeholder="0 - 100"
                />
              </div>

              <div className="field">
                <label htmlFor="practical">Practical marks (out of 50)</label>
                <input
                  id="practical"
                  type="number"
                  step="0.5"
                  value={practical}
                  onChange={(e) => setPractical(e.target.value)}
                  placeholder="0 - 50"
                />
              </div>

              <div className="field">
                <label htmlFor="internal-1">Internal Test 1 (out of 28)</label>
                <input
                  id="internal-1"
                  type="number"
                  step="0.5"
                  value={internal1}
                  onChange={(e) => setInternal1(e.target.value)}
                  placeholder="0 - 28"
                />
              </div>

              <div className="field">
                <label htmlFor="internal-2">Internal Test 2 (out of 42)</label>
                <input
                  id="internal-2"
                  type="number"
                  step="0.5"
                  value={internal2}
                  onChange={(e) => setInternal2(e.target.value)}
                  placeholder="0 - 42"
                />
              </div>

              <div className="field">
                <label htmlFor="assignment">Assignments score (out of 10)</label>
                <input
                  id="assignment"
                  type="number"
                  step="0.5"
                  value={assignment}
                  onChange={(e) => setAssignment(e.target.value)}
                  placeholder="0 - 10"
                />
              </div>

              <div className="field">
                <label htmlFor="prev-exam">Previous Sem Marks (out of 100)</label>
                <input
                  id="prev-exam"
                  type="number"
                  step="0.5"
                  value={prevExam}
                  onChange={(e) => setPrevExam(e.target.value)}
                  placeholder="0 - 100"
                />
              </div>
            </div>

            <div className="info-strip">
              Rules: At Risk (Attendance &lt; 60% OR Overall &lt; 50%) &bull; Good (Attendance &ge; 75% AND Overall &ge; 75%) &bull; Average (else)
            </div>

            <button className="btn-primary" type="submit" disabled={loading}>
              {loading ? 'Predicting...' : 'Predict performance'}
            </button>
          </form>
        </div>

        <div>
          <div className="card">
            <h2 className="card-title">Predicted category</h2>
            {result ? (
              <>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '12px', marginBottom: '14px' }}>
                  <CategoryChip category={result.category} />
                  <span style={{ fontSize: '13px', color: '#64748B', fontWeight: 500 }}>
                    ML Confidence: {result.confidence}% &bull; Overall Score: {result.overall_score}%
                  </span>
                </div>
                <div style={{ fontSize: '13px', color: '#475569', marginBottom: '8px' }}>
                  Estimated Final Marks (Random Forest Regressor): <strong>{result.predicted_final_marks} / 100</strong>
                </div>
                <div className="card-subtext">
                  Estimates only; the teacher makes the final decision.
                </div>
              </>
            ) : (
              <p className="card-subtext">Submit student details to generate an estimate.</p>
            )}
          </div>

          <div className="card">
            <h2 className="card-title">Why this flag?</h2>
            {result && result.factors ? (
              <>
                {result.factors.map((f) => (
                  <div className="factor-row" key={f.name}>
                    <div className="factor-header">
                      <span>{f.label}</span>
                      <span className="val">
                        {f.value_display} (SHAP {f.shap_value >= 0 ? `+${f.shap_value}` : f.shap_value})
                      </span>
                    </div>
                    <div className="factor-track">
                      <div
                        className="factor-fill"
                        style={{
                          width: `${f.score_pct}%`,
                          backgroundColor: getBarColor(f.status),
                        }}
                      />
                    </div>
                  </div>
                ))}
                <div className="card-subtext" style={{ marginTop: '12px' }}>
                  Contributing factors computed via TreeExplainer SHAP values on the trained Random Forest model.
                </div>
              </>
            ) : (
              <p className="card-subtext">Factor attributions will appear here.</p>
            )}
          </div>

          <div className="card">
            <h2 className="card-title">Suggested next step</h2>
            <p style={{ margin: 0, fontSize: '14px', lineHeight: 1.55, color: '#1B2340' }}>
              {result ? result.suggested_next_step : 'Enter student inputs to view recommended next steps.'}
            </p>
          </div>
        </div>
      </div>

      <p className="footer-note">
        Student IDs are anonymised. Data is used only with permission. Estimates only; the teacher makes the final decision.
      </p>
    </div>
  )
}

import React, { useEffect, useState } from 'react'
import { apiRequest } from '../api'
import CategoryChip from './CategoryChip'

export default function StudentParentPortal({ token, user }) {
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)

  async function loadPortal() {
    try {
      const res = await apiRequest('/portal/student', { token })
      setData(res)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadPortal()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [token])

  async function handleMarkRead(id) {
    try {
      await apiRequest(`/remarks/${id}/read`, { method: 'PATCH', token })
      await loadPortal()
    } catch (err) {
      setError(err.message)
    }
  }

  if (loading) {
    return (
      <div className="card">
        <p style={{ margin: 0, color: '#64748B', fontSize: '14px' }}>Loading academic portal...</p>
      </div>
    )
  }

  if (error) {
    return <div className="error-box">{error}</div>
  }

  const { student, prediction, remarks, unread_remarks } = data

  function barColor(status) {
    if (status === 'low') return '#B91C1C'
    if (status === 'good') return '#2DD4A0'
    return '#F5B731'
  }

  return (
    <div>
      <div className="page-header">
        <h1 className="page-title">
          {user.role === 'parent' ? 'Parent portal' : 'Student portal'} ({student.student_id})
        </h1>
        <p className="page-subtitle">
          Pre-exam progress summary, predicted academic category, and teacher remarks. Estimates only; the teacher makes the final decision.
        </p>
      </div>

      <div className="grid-4">
        <div className="kpi-card">
          <div className="kpi-label">Attendance</div>
          <div className="kpi-value">{student.attendance}%</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Overall Score</div>
          <div className="kpi-value">{student.overall_score}%</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Current Standing</div>
          <div style={{ marginTop: '10px' }}>
            <CategoryChip category={prediction.category} />
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Unread Faculty Remarks</div>
          <div className="kpi-value">{unread_remarks}</div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h2 className="card-title">Assessment breakdown ({student.subject})</h2>
          <div className="table-wrap">
            <table className="data-table">
              <tbody>
                <tr>
                  <td>Internal Test 1 (MST-I)</td>
                  <td><strong>{student.internal_1} / 28</strong></td>
                </tr>
                <tr>
                  <td>Internal Test 2 (MST-II)</td>
                  <td><strong>{student.internal_2} / 42</strong></td>
                </tr>
                <tr>
                  <td>Assignment Score</td>
                  <td><strong>{student.assignment} / 10</strong></td>
                </tr>
                <tr>
                  <td>Practical + End Viva</td>
                  <td><strong>{student.practical} / 50</strong></td>
                </tr>
                <tr>
                  <td>Previous Semester (Sem 3 %)</td>
                  <td><strong>{student.prev_exam_marks} / 100</strong></td>
                </tr>
                <tr>
                  <td>ML Predicted Final Score</td>
                  <td><strong>{prediction.predicted_final_marks} / 100</strong></td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <h2 className="card-title">Why this flag? (SHAP insights)</h2>
          {prediction.factors.map((f) => (
            <div className="factor-row" key={f.name}>
              <div className="factor-header">
                <span>{f.label}</span>
                <span className="val">{f.value_display}</span>
              </div>
              <div className="factor-track">
                <div
                  className="factor-fill"
                  style={{ width: `${f.score_pct}%`, backgroundColor: barColor(f.status) }}
                />
              </div>
            </div>
          ))}
          <div className="card-subtext" style={{ marginTop: '12px' }}>
            {prediction.suggested_next_step}
          </div>
        </div>
      </div>

      <div className="card">
        <h2 className="card-title">Faculty remarks inbox</h2>
        {remarks.length === 0 ? (
          <p className="card-subtext">No remarks recorded yet.</p>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Date</th>
                  <th>Faculty</th>
                  <th>Remark</th>
                  <th>Status</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {remarks.map((r) => (
                  <tr key={r.id}>
                    <td style={{ fontSize: '12.5px', color: '#64748B' }}>{r.created_at}</td>
                    <td style={{ fontWeight: 600 }}>{r.faculty_name}</td>
                    <td>{r.remark_text}</td>
                    <td>
                      <span className={`chip-sm ${r.is_read ? 'chip-good' : 'chip-average'}`}>
                        {r.is_read ? 'Read' : 'Unread'}
                      </span>
                    </td>
                    <td>
                      {!r.is_read ? (
                        <button
                          type="button"
                          className="btn-secondary"
                          onClick={() => handleMarkRead(r.id)}
                        >
                          Mark as read
                        </button>
                      ) : (
                        <span style={{ fontSize: '12px', color: '#64748B' }}>Acknowledged</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <p className="footer-note">
        Student IDs are anonymised. Estimates only; the teacher makes the final decision.
      </p>
    </div>
  )
}

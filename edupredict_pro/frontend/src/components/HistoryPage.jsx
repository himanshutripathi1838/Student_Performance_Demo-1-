import React, { useEffect, useState } from 'react'
import { apiRequest } from '../api'
import CategoryChip from './CategoryChip'

export default function HistoryPage({ token, user }) {
  const [rows, setRows] = useState([])
  const [filterCat, setFilterCat] = useState('All')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)

  async function fetchHistory(cat) {
    setLoading(true)
    try {
      const data = await apiRequest(`/predictions?category=${encodeURIComponent(cat)}`, { token })
      setRows(data.predictions || [])
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchHistory(filterCat)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [token, filterCat])

  function exportCsv() {
    if (rows.length === 0) return
    const headers = ['Timestamp', 'Student ID', 'Attendance (%)', 'Internal 1', 'Internal 2', 'Assignment', 'Practical (50)', 'Prev Exam', 'Overall (%)', 'Category', 'Main Reason']
    const csvLines = [headers.join(',')]
    rows.forEach((r) => {
      csvLines.push(
        [
          `"${r.created_at}"`,
          `"${r.student_id}"`,
          r.attendance,
          r.internal_1,
          r.internal_2,
          r.assignment,
          r.practical,
          r.prev_exam_marks,
          r.overall_score,
          `"${r.category}"`,
          `"${r.main_reason}"`,
        ].join(',')
      )
    })
    const blob = new Blob([csvLines.join('\n')], { type: 'text/csv;charset=utf-8;' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'prediction_history.csv'
    a.click()
    URL.revokeObjectURL(url)
  }

  async function clearAll() {
    try {
      await apiRequest('/predictions', { method: 'DELETE', token })
      await fetchHistory(filterCat)
    } catch (err) {
      setError(err.message)
    }
  }

  return (
    <div>
      <div className="page-header">
        <h1 className="page-title">Prediction history</h1>
        <p className="page-subtitle">
          Past student predictions stored in SQLite. Estimates only; the teacher makes the final decision.
        </p>
      </div>

      {error && <div className="error-box">{error}</div>}

      <div className="card">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px', marginBottom: '16px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <label htmlFor="cat-filter" style={{ fontSize: '13px', fontWeight: 600 }}>Category:</label>
            <select
              id="cat-filter"
              value={filterCat}
              onChange={(e) => setFilterCat(e.target.value)}
              style={{ padding: '7px 12px', borderRadius: '8px', border: '1px solid #CBD5E1', fontFamily: 'inherit' }}
            >
              <option value="All">All</option>
              <option value="Good">Good</option>
              <option value="Average">Average</option>
              <option value="At Risk">At Risk</option>
            </select>
          </div>

          <div style={{ display: 'flex', gap: '10px' }}>
            <button type="button" className="btn-secondary" onClick={exportCsv} disabled={rows.length === 0}>
              Export CSV
            </button>
            {user.role === 'admin' && (
              <button type="button" className="btn-secondary" onClick={clearAll} disabled={rows.length === 0}>
                Clear history
              </button>
            )}
          </div>
        </div>

        {loading ? (
          <p className="card-subtext">Loading prediction history...</p>
        ) : rows.length === 0 ? (
          <p className="card-subtext">No past predictions found in SQLite.</p>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Timestamp</th>
                  <th>Student ID</th>
                  <th>Attendance</th>
                  <th>Internals</th>
                  <th>Assignment</th>
                  <th>Practical</th>
                  <th>Overall</th>
                  <th>Category</th>
                  <th>Main reason</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.id}>
                    <td style={{ fontSize: '12px', color: '#64748B' }}>{r.created_at}</td>
                    <td style={{ fontWeight: 600 }}>{r.student_id}</td>
                    <td>{r.attendance}%</td>
                    <td>{Math.round(r.internal_1 + r.internal_2)} / 70</td>
                    <td>{r.assignment} / 10</td>
                    <td>{r.practical} / 50</td>
                    <td>{r.overall_score}%</td>
                    <td><CategoryChip category={r.category} small /></td>
                    <td style={{ color: '#475569' }}>{r.main_reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <p className="footer-note">
        Student IDs are anonymised. Data is used only with permission.
      </p>
    </div>
  )
}

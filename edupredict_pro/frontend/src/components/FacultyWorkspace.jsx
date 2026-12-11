import React, { useEffect, useState } from 'react'
import { apiRequest } from '../api'
import CategoryChip from './CategoryChip'

export default function FacultyWorkspace({ token }) {
  const [subTab, setSubTab] = useState('attendance')
  const [students, setStudents] = useState([])
  const [remarks, setRemarks] = useState([])
  const [attDate, setAttDate] = useState(new Date().toISOString().slice(0, 10))
  const [attMap, setAttMap] = useState({})

  // Marks entry state
  const [selectedStudentId, setSelectedStudentId] = useState('')
  const [i1, setI1] = useState('')
  const [i2, setI2] = useState('')
  const [asn, setAsn] = useState('')
  const [prac, setPrac] = useState('')

  // Remarks state
  const [remarkSid, setRemarkSid] = useState('')
  const [remarkText, setRemarkText] = useState('')

  const [message, setMessage] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  async function fetchAll() {
    try {
      const [sRes, rRes] = await Promise.all([
        apiRequest('/students', { token }),
        apiRequest('/remarks', { token }),
      ])
      const list = sRes.students || []
      setStudents(list)
      setRemarks(rRes.remarks || [])

      const initMap = {}
      list.slice(0, 22).forEach((s) => {
        initMap[s.student_id] = 'Present'
      })
      setAttMap(initMap)

      if (list.length > 0 && !selectedStudentId) {
        const first = list[0]
        setSelectedStudentId(first.student_id)
        setI1(String(first.internal_1))
        setI2(String(first.internal_2))
        setAsn(String(first.assignment))
        setPrac(String(first.practical))
        setRemarkSid(first.student_id)
      }
    } catch (err) {
      setError(err.message)
    }
  }

  useEffect(() => {
    fetchAll()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [token])

  function handleSelectMarksStudent(sid) {
    setSelectedStudentId(sid)
    const st = students.find((s) => s.student_id === sid)
    if (st) {
      setI1(String(st.internal_1))
      setI2(String(st.internal_2))
      setAsn(String(st.assignment))
      setPrac(String(st.practical))
    }
  }

  async function submitBulkAttendance() {
    setError('')
    setMessage('')
    setLoading(true)
    try {
      const records = Object.entries(attMap).map(([student_id, status]) => ({
        student_id,
        status,
      }))
      const res = await apiRequest('/faculty/attendance', {
        method: 'POST',
        token,
        body: { date: attDate, records },
      })
      setMessage(res.message)
      await fetchAll()
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  async function submitMarks(e) {
    e.preventDefault()
    setError('')
    setMessage('')
    if (!selectedStudentId) {
      setError('Please select a student record.')
      return
    }
    setLoading(true)
    try {
      const res = await apiRequest('/faculty/marks', {
        method: 'POST',
        token,
        body: {
          student_id: selectedStudentId,
          internal_1: Number(i1),
          internal_2: Number(i2),
          assignment: Number(asn),
          practical: Number(prac),
        },
      })
      setMessage(`${res.message} Updated Category: ${res.category} (${res.overall_score}%)`)
      await fetchAll()
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  async function submitRemark(e) {
    e.preventDefault()
    setError('')
    setMessage('')
    if (!remarkText.trim()) {
      setError('Remark message cannot be empty.')
      return
    }
    setLoading(true)
    try {
      const res = await apiRequest('/remarks', {
        method: 'POST',
        token,
        body: {
          student_id: remarkSid,
          remark_text: remarkText.trim(),
        },
      })
      setMessage(res.message)
      setRemarkText('')
      await fetchAll()
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div>
      <div className="page-header">
        <h1 className="page-title">Faculty workspace</h1>
        <p className="page-subtitle">
          Mark bulk attendance, update assessment scores, and send remarks with read tracking.
        </p>
      </div>

      <div style={{ display: 'flex', gap: '10px', marginBottom: '18px', flexWrap: 'wrap' }}>
        <button
          type="button"
          className={subTab === 'attendance' ? 'btn-primary' : 'btn-secondary'}
          style={subTab === 'attendance' ? { width: 'auto' } : {}}
          onClick={() => {
            setSubTab('attendance')
            setMessage('')
            setError('')
          }}
        >
          Bulk Attendance Marking
        </button>
        <button
          type="button"
          className={subTab === 'marks' ? 'btn-primary' : 'btn-secondary'}
          style={subTab === 'marks' ? { width: 'auto' } : {}}
          onClick={() => {
            setSubTab('marks')
            setMessage('')
            setError('')
          }}
        >
          Marks Entry (MST & Practicals)
        </button>
        <button
          type="button"
          className={subTab === 'remarks' ? 'btn-primary' : 'btn-secondary'}
          style={subTab === 'remarks' ? { width: 'auto' } : {}}
          onClick={() => {
            setSubTab('remarks')
            setMessage('')
            setError('')
          }}
        >
          Faculty Remarks & Read Tracking
        </button>
      </div>

      {error && <div className="error-box">{error}</div>}
      {message && <div className="success-box">{message}</div>}

      {subTab === 'attendance' && (
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px', marginBottom: '16px' }}>
            <h2 className="card-title" style={{ margin: 0 }}>Bulk attendance sheet (AL-402 cohort)</h2>
            <div style={{ display: 'flex', gap: '10px', alignItems: 'center' }}>
              <input
                type="date"
                value={attDate}
                onChange={(e) => setAttDate(e.target.value)}
                style={{ padding: '7px 10px', border: '1px solid #CBD5E1', borderRadius: '8px', fontFamily: 'inherit' }}
              />
              <button
                type="button"
                className="btn-secondary"
                onClick={() => {
                  const allP = {}
                  Object.keys(attMap).forEach((k) => {
                    allP[k] = 'Present'
                  })
                  setAttMap(allP)
                }}
              >
                Mark All Present
              </button>
            </div>
          </div>

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Student ID</th>
                  <th>Subject</th>
                  <th>Current Attendance</th>
                  <th>Current Category</th>
                  <th>Session Status</th>
                </tr>
              </thead>
              <tbody>
                {students.slice(0, 22).map((s) => (
                  <tr key={s.student_id}>
                    <td style={{ fontWeight: 600 }}>{s.student_id}</td>
                    <td>{s.subject}</td>
                    <td>{s.attendance}%</td>
                    <td><CategoryChip category={s.category} small /></td>
                    <td>
                      <select
                        value={attMap[s.student_id] || 'Present'}
                        onChange={(e) =>
                          setAttMap((prev) => ({ ...prev, [s.student_id]: e.target.value }))
                        }
                        style={{ padding: '6px 10px', borderRadius: '6px', border: '1px solid #CBD5E1' }}
                      >
                        <option value="Present">Present</option>
                        <option value="Absent">Absent</option>
                      </select>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div style={{ marginTop: '18px', maxWidth: '280px' }}>
            <button type="button" className="btn-primary" onClick={submitBulkAttendance} disabled={loading}>
              {loading ? 'Saving...' : 'Submit Attendance'}
            </button>
          </div>
        </div>
      )}

      {subTab === 'marks' && (
        <div className="grid-2">
          <div className="card">
            <h2 className="card-title">Update student marks</h2>
            <form onSubmit={submitMarks}>
              <div className="field">
                <label htmlFor="marks-student">Student Record (anonymised)</label>
                <select
                  id="marks-student"
                  value={selectedStudentId}
                  onChange={(e) => handleSelectMarksStudent(e.target.value)}
                >
                  {students.map((s) => (
                    <option key={s.student_id} value={s.student_id}>
                      {s.student_id} ({s.subject} - {s.category} - {s.overall_score}%)
                    </option>
                  ))}
                </select>
              </div>

              <div className="form-grid-2">
                <div className="field">
                  <label htmlFor="m-i1">Internal Test 1 (out of 28)</label>
                  <input id="m-i1" type="number" step="0.5" value={i1} onChange={(e) => setI1(e.target.value)} />
                </div>
                <div className="field">
                  <label htmlFor="m-i2">Internal Test 2 (out of 42)</label>
                  <input id="m-i2" type="number" step="0.5" value={i2} onChange={(e) => setI2(e.target.value)} />
                </div>
                <div className="field">
                  <label htmlFor="m-asn">Assignment Score (out of 10)</label>
                  <input id="m-asn" type="number" step="0.5" value={asn} onChange={(e) => setAsn(e.target.value)} />
                </div>
                <div className="field">
                  <label htmlFor="m-prac">Practical + End Viva (out of 50)</label>
                  <input id="m-prac" type="number" step="0.5" value={prac} onChange={(e) => setPrac(e.target.value)} />
                </div>
              </div>

              <button type="submit" className="btn-primary" disabled={loading}>
                {loading ? 'Updating...' : 'Save Marks & Recalculate'}
              </button>
            </form>
          </div>

          <div className="card">
            <h2 className="card-title">At-Risk & borderline records</h2>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Student ID</th>
                    <th>Attendance</th>
                    <th>Overall</th>
                    <th>Category</th>
                  </tr>
                </thead>
                <tbody>
                  {students
                    .filter((s) => s.category === 'At Risk' || s.overall_score < 60)
                    .slice(0, 10)
                    .map((s) => (
                      <tr key={s.student_id}>
                        <td style={{ fontWeight: 600 }}>{s.student_id}</td>
                        <td>{s.attendance}%</td>
                        <td>{s.overall_score}%</td>
                        <td><CategoryChip category={s.category} small /></td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {subTab === 'remarks' && (
        <div className="grid-2">
          <div className="card">
            <h2 className="card-title">Send faculty remark</h2>
            <form onSubmit={submitRemark}>
              <div className="field">
                <label htmlFor="remark-sid">Student Record (anonymised)</label>
                <select id="remark-sid" value={remarkSid} onChange={(e) => setRemarkSid(e.target.value)}>
                  {students.map((s) => (
                    <option key={s.student_id} value={s.student_id}>
                      {s.student_id} ({s.category})
                    </option>
                  ))}
                </select>
              </div>
              <div className="field">
                <label htmlFor="remark-msg">Guidance / Remark</label>
                <textarea
                  id="remark-msg"
                  rows="4"
                  value={remarkText}
                  onChange={(e) => setRemarkText(e.target.value)}
                  placeholder="Write academic guidance or counselling schedule..."
                />
              </div>
              <button type="submit" className="btn-primary" disabled={loading}>
                {loading ? 'Sending...' : 'Send Remark'}
              </button>
            </form>
          </div>

          <div className="card">
            <h2 className="card-title">Sent remarks & read status</h2>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Student ID</th>
                    <th>Remark</th>
                    <th>Read Status</th>
                  </tr>
                </thead>
                <tbody>
                  {remarks.map((r) => (
                    <tr key={r.id}>
                      <td style={{ fontWeight: 600 }}>{r.student_id}</td>
                      <td>
                        <div style={{ fontSize: '13px', marginBottom: '4px' }}>{r.remark_text}</div>
                        <div style={{ fontSize: '11.5px', color: '#64748B' }}>{r.created_at}</div>
                      </td>
                      <td>
                        <span className={`chip-sm ${r.is_read ? 'chip-good' : 'chip-average'}`}>
                          {r.is_read ? 'Read' : 'Unread'}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      <p className="footer-note">
        Student IDs are anonymised. Estimates only; the teacher makes the final decision.
      </p>
    </div>
  )
}

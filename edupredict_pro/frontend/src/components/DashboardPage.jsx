import React, { useEffect, useState } from 'react'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Cell,
  ScatterChart,
  Scatter,
  CartesianGrid,
} from 'recharts'
import { apiRequest } from '../api'
import CategoryChip from './CategoryChip'

const CATEGORY_COLORS = {
  Good: '#2DD4A0',
  Average: '#F5B731',
  'At Risk': '#B91C1C',
}

export default function DashboardPage({ token }) {
  const [dashboard, setDashboard] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    let active = true
    async function load() {
      try {
        const data = await apiRequest('/dashboard', { token })
        if (active) setDashboard(data)
      } catch (err) {
        if (active) setError(err.message)
      } finally {
        if (active) setLoading(false)
      }
    }
    load()
    return () => {
      active = false
    }
  }, [token])

  if (loading) {
    return (
      <div className="card">
        <p style={{ margin: 0, fontSize: '14px', color: '#64748B' }}>Loading class overview...</p>
      </div>
    )
  }

  if (error) {
    return <div className="error-box">{error}</div>
  }

  const { kpis, category_distribution, score_bands, scatter_points, feature_importances, model_benchmarks, top_students, recent_predictions } = dashboard
  const rfMetrics = model_benchmarks?.classifier_metrics?.['Random Forest']
  const regMetrics = model_benchmarks?.regression_metrics

  return (
    <div>
      <div className="page-header">
        <h1 className="page-title">Class overview</h1>
        <p className="page-subtitle">
          Real category counts, feature importances, and academic patterns computed from preprocessed college records. Estimates only; the teacher makes the final decision.
        </p>
      </div>

      {/* 4 KPI Cards */}
      <div className="grid-4">
        <div className="kpi-card">
          <div className="kpi-label">Total records</div>
          <div className="kpi-value">{kpis.total}</div>
        </div>
        <div className="kpi-card">
          <div>
            <CategoryChip category="Good" small />
          </div>
          <div className="kpi-value">{kpis.good}</div>
        </div>
        <div className="kpi-card">
          <div>
            <CategoryChip category="Average" small />
          </div>
          <div className="kpi-value">{kpis.average}</div>
        </div>
        <div className="kpi-card">
          <div>
            <CategoryChip category="At Risk" small />
          </div>
          <div className="kpi-value">{kpis.at_risk}</div>
        </div>
      </div>

      {/* Category Distribution & Feature Importance */}
      <div className="grid-2">
        <div className="card">
          <h2 className="card-title">Category distribution</h2>
          <div style={{ width: '100%', height: 220 }}>
            <ResponsiveContainer>
              <BarChart data={category_distribution} margin={{ top: 10, right: 16, left: -12, bottom: 0 }}>
                <XAxis dataKey="category" tick={{ fill: '#1B2340', fontSize: 13 }} axisLine={{ stroke: '#CBD5E1' }} tickLine={false} />
                <YAxis tick={{ fill: '#64748B', fontSize: 12 }} axisLine={false} tickLine={false} />
                <Tooltip />
                <Bar dataKey="count" radius={[6, 6, 0, 0]} barSize={56}>
                  {category_distribution.map((entry) => (
                    <Cell key={entry.category} fill={CATEGORY_COLORS[entry.category]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <h2 className="card-title">What drives predictions</h2>
          {feature_importances.map((item) => (
            <div className="factor-row" key={item.feature}>
              <div className="factor-header">
                <span>{item.feature}</span>
                <span className="val">{item.importance}%</span>
              </div>
              <div className="factor-track">
                <div
                  className="factor-fill"
                  style={{
                    width: `${Math.min(100, Math.max(4, item.importance * 2))}%`,
                    backgroundColor: '#1B2340',
                  }}
                />
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Marks Distribution & Attendance vs Overall Scatter */}
      <div className="grid-2">
        <div className="card">
          <h2 className="card-title">Overall score distribution</h2>
          <div style={{ width: '100%', height: 230 }}>
            <ResponsiveContainer>
              <BarChart data={score_bands} margin={{ top: 10, right: 16, left: -12, bottom: 0 }}>
                <XAxis dataKey="band" tick={{ fill: '#1B2340', fontSize: 12 }} axisLine={{ stroke: '#CBD5E1' }} tickLine={false} />
                <YAxis tick={{ fill: '#64748B', fontSize: 12 }} axisLine={false} tickLine={false} />
                <Tooltip />
                <Bar dataKey="count" fill="#1B2340" radius={[6, 6, 0, 0]} barSize={40} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <h2 className="card-title">Attendance vs overall score</h2>
          <div style={{ width: '100%', height: 230 }}>
            <ResponsiveContainer>
              <ScatterChart margin={{ top: 10, right: 16, left: -12, bottom: 0 }}>
                <CartesianGrid stroke="#F1F5F9" />
                <XAxis type="number" dataKey="attendance" name="Attendance" unit="%" domain={[35, 100]} tick={{ fill: '#64748B', fontSize: 12 }} />
                <YAxis type="number" dataKey="overall_score" name="Overall Score" domain={[35, 100]} tick={{ fill: '#64748B', fontSize: 12 }} />
                <Tooltip cursor={{ strokeDasharray: '3 3' }} />
                <Scatter name="Good" data={scatter_points.filter((p) => p.category === 'Good')} fill="#2DD4A0" />
                <Scatter name="Average" data={scatter_points.filter((p) => p.category === 'Average')} fill="#F5B731" />
                <Scatter name="At Risk" data={scatter_points.filter((p) => p.category === 'At Risk')} fill="#B91C1C" />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Real Model Test Evaluation & Ranking Board */}
      <div className="grid-2">
        <div className="card">
          <h2 className="card-title">Model evaluation (held-out test split)</h2>
          <div className="info-strip" style={{ marginBottom: '12px' }}>
            Computed directly from test split ({model_benchmarks.test_size} test / {model_benchmarks.train_size} train records).
          </div>
          {rfMetrics && (
            <div className="table-wrap">
              <table className="data-table">
                <tbody>
                  <tr>
                    <td>Random Forest Classifier Accuracy</td>
                    <td><strong>{(rfMetrics.accuracy * 100).toFixed(1)}%</strong></td>
                  </tr>
                  <tr>
                    <td>Weighted Precision / Recall / F1</td>
                    <td>
                      <strong>
                        {(rfMetrics.precision * 100).toFixed(1)}% / {(rfMetrics.recall * 100).toFixed(1)}% / {(rfMetrics.f1_score * 100).toFixed(1)}%
                      </strong>
                    </td>
                  </tr>
                  <tr>
                    <td>At-Risk Class Recall</td>
                    <td><strong>{(rfMetrics.per_class['At Risk'].recall * 100).toFixed(1)}%</strong></td>
                  </tr>
                  {regMetrics && (
                    <tr>
                      <td>Random Forest Regressor (Pre-exam to Final)</td>
                      <td><strong>R&sup2; = {regMetrics.r2} &bull; MAE = {regMetrics.mae} marks</strong></td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="card">
          <h2 className="card-title">Top ranking records</h2>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Rank</th>
                  <th>Student ID</th>
                  <th>Attendance</th>
                  <th>Overall</th>
                  <th>Category</th>
                </tr>
              </thead>
              <tbody>
                {top_students.map((s, idx) => (
                  <tr key={s.student_id}>
                    <td>#{idx + 1}</td>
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

      {/* Recent predictions table */}
      <div className="card">
        <h2 className="card-title">Recent predictions</h2>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Student ID</th>
                <th>Attendance</th>
                <th>Internals</th>
                <th>Category</th>
                <th>Main reason</th>
              </tr>
            </thead>
            <tbody>
              {recent_predictions.map((row) => (
                <tr key={row.id}>
                  <td style={{ fontWeight: 600 }}>{row.student_id}</td>
                  <td>{row.attendance}%</td>
                  <td>{Math.round(row.internal_1 + row.internal_2)} / 70</td>
                  <td><CategoryChip category={row.category} small /></td>
                  <td style={{ color: '#475569' }}>{row.main_reason}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <p className="footer-note">
        Student IDs are anonymised. Data is used only with permission. Estimates only; the teacher makes the final decision.
      </p>
    </div>
  )
}

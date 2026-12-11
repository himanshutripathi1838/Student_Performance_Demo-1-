import React, { useState } from 'react'
import { apiRequest } from '../api'

const DEMO_ACCOUNTS = [
  { label: 'Admin Portal', username: 'admin', password: 'admin123' },
  { label: 'Faculty Portal', username: 'faculty', password: 'faculty123' },
  { label: 'Student Portal', username: 'student', password: 'student123' },
  { label: 'Parent Portal', username: 'parent', password: 'parent123' },
]

export default function LoginPage({ onLoginSuccess }) {
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  async function handleSubmit(e) {
    e.preventDefault()
    setError('')
    if (!username.trim() || !password) {
      setError('Please enter both username and password.')
      return
    }
    setLoading(true)
    try {
      const data = await apiRequest('/auth/login', {
        method: 'POST',
        body: { username: username.trim(), password },
      })
      onLoginSuccess(data.token, data.user)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  async function quickLogin(account) {
    setUsername(account.username)
    setPassword(account.password)
    setError('')
    setLoading(true)
    try {
      const data = await apiRequest('/auth/login', {
        method: 'POST',
        body: { username: account.username, password: account.password },
      })
      onLoginSuccess(data.token, data.user)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="login-shell">
      <header className="navbar">
        <div className="navbar-inner">
          <div className="nav-brand">
            <img src="/sistec-logo.png" alt="SISTec Logo" className="nav-logo" />
            <span className="sep">|</span>
            <span className="sub">Student Performance Predictor</span>
          </div>
        </div>
      </header>

      <main className="login-center">
        <div className="login-card">
          <h1 className="page-title" style={{ marginTop: 0, fontSize: '22px' }}>
            Login
          </h1>
          <p className="page-subtitle" style={{ marginBottom: '20px' }}>
            Role-based access for Admin, Faculty, Students, and Parents.
          </p>

          {error && <div className="error-box">{error}</div>}

          <form onSubmit={handleSubmit}>
            <div className="field">
              <label htmlFor="login-username">Username</label>
              <input
                id="login-username"
                type="text"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                placeholder="Enter username (e.g. faculty)"
                autoComplete="username"
              />
            </div>

            <div className="field">
              <label htmlFor="login-password">Password</label>
              <input
                id="login-password"
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Enter password"
                autoComplete="current-password"
              />
            </div>

            <button className="btn-primary" type="submit" disabled={loading}>
              {loading ? 'Signing in...' : 'Sign in'}
            </button>
          </form>

          <div style={{ marginTop: '20px', borderTop: '1px solid #E2E8F0', paddingTop: '16px' }}>
            <div style={{ fontSize: '12.5px', fontWeight: 600, color: '#64748B' }}>
              Quick portal sign-in (local demo accounts)
            </div>
            <div className="quick-role-grid">
              {DEMO_ACCOUNTS.map((acc) => (
                <button
                  key={acc.username}
                  type="button"
                  className="btn-secondary"
                  onClick={() => quickLogin(acc)}
                  disabled={loading}
                >
                  {acc.label}
                </button>
              ))}
            </div>
          </div>

          <p className="footer-note" style={{ marginBottom: 0 }}>
            Estimates only; the teacher makes the final decision. Student IDs are anonymised.
          </p>
        </div>
      </main>
    </div>
  )
}

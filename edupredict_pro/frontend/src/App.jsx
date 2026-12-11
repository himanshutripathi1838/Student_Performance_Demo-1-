import React, { useEffect, useState } from 'react'
import { apiRequest } from './api'
import LoginPage from './components/LoginPage'
import PredictPage from './components/PredictPage'
import DashboardPage from './components/DashboardPage'
import FacultyWorkspace from './components/FacultyWorkspace'
import StudentParentPortal from './components/StudentParentPortal'
import HistoryPage from './components/HistoryPage'

function getAllowedTabs(role) {
  if (role === 'admin') {
    return [
      { id: 'Predict', label: 'Predict' },
      { id: 'Dashboard', label: 'Dashboard' },
      { id: 'Faculty', label: 'Faculty Tools' },
      { id: 'History', label: 'History' },
    ]
  }
  if (role === 'faculty') {
    return [
      { id: 'Predict', label: 'Predict' },
      { id: 'Dashboard', label: 'Dashboard' },
      { id: 'Faculty', label: 'Faculty Tools' },
      { id: 'History', label: 'History' },
    ]
  }
  if (role === 'student') {
    return [
      { id: 'Portal', label: 'My Portal' },
      { id: 'Predict', label: 'Predict' },
      { id: 'History', label: 'History' },
    ]
  }
  return [
    { id: 'Portal', label: 'Parent Portal' },
    { id: 'History', label: 'History' },
  ]
}

export default function App() {
  const [token, setToken] = useState(() => localStorage.getItem('edupredict_token') || '')
  const [user, setUser] = useState(() => {
    try {
      const raw = localStorage.getItem('edupredict_user')
      return raw ? JSON.parse(raw) : null
    } catch {
      return null
    }
  })
  const [activeTab, setActiveTab] = useState('Predict')

  useEffect(() => {
    if (!token) return
    apiRequest('/auth/me', { token })
      .then((res) => {
        if (res.user) {
          setUser(res.user)
          const tabs = getAllowedTabs(res.user.role)
          if (!tabs.some((t) => t.id === activeTab)) {
            setActiveTab(tabs[0].id)
          }
        }
      })
      .catch(() => {
        handleLogout()
      })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [token])

  function handleLoginSuccess(newToken, newUser) {
    localStorage.setItem('edupredict_token', newToken)
    localStorage.setItem('edupredict_user', JSON.stringify(newUser))
    setToken(newToken)
    setUser(newUser)
    const tabs = getAllowedTabs(newUser.role)
    setActiveTab(tabs[0].id)
  }

  function handleLogout() {
    localStorage.removeItem('edupredict_token')
    localStorage.removeItem('edupredict_user')
    setToken('')
    setUser(null)
  }

  if (!token || !user) {
    return <LoginPage onLoginSuccess={handleLoginSuccess} />
  }

  const tabs = getAllowedTabs(user.role)

  return (
    <div>
      <header className="navbar">
        <div className="navbar-inner">
          <div className="nav-brand">
            <img src="/sistec-logo.png" alt="SISTec Logo" className="nav-logo" />
            <span className="sep">|</span>
            <span className="sub">Student Performance Predictor</span>
          </div>

          <nav className="nav-links" aria-label="Primary Navigation">
            {tabs.map((tab) => (
              <button
                key={tab.id}
                type="button"
                className={`nav-link ${activeTab === tab.id ? 'active' : ''}`}
                onClick={() => setActiveTab(tab.id)}
              >
                {tab.label}
              </button>
            ))}
          </nav>

          <div className="nav-user">
            <span className="role-pill">{user.role}</span>
            <button type="button" className="btn-logout" onClick={handleLogout}>
              Sign out
            </button>
          </div>
        </div>
      </header>

      <main className="container">
        {activeTab === 'Predict' && <PredictPage token={token} user={user} />}
        {activeTab === 'Dashboard' && <DashboardPage token={token} />}
        {activeTab === 'Faculty' && <FacultyWorkspace token={token} />}
        {activeTab === 'Portal' && <StudentParentPortal token={token} user={user} />}
        {activeTab === 'History' && <HistoryPage token={token} user={user} />}
      </main>
    </div>
  )
}

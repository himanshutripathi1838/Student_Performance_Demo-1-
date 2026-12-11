# EduPredict Pro — Flask + React + ML Full-Stack System

Full-stack student performance prediction and academic tracking system built with **Flask**, **React (Vite + Recharts)**, **Scikit-learn (Random Forest)**, **SHAP**, and **SQLite**, powered by `StudentDataset.csv`.

## Architecture
- `backend/`: Python Flask REST API with JWT authentication (`PyJWT`), Random Forest classifier/regressor + SHAP `TreeExplainer` (`ml_service.py`), and SQLite relational schema (`db.py`).
- `frontend/`: React 18 + Vite + Recharts single-page application served directly by Flask from `frontend/dist`.

## Run Locally
```powershell
# 1. Start the Flask backend + React production UI
C:\Users\singh\anaconda3\python.exe "g:\Student Performance\edupredict_pro\backend\app.py"
```
Open **http://localhost:5000** in your browser.

## Role-Based Portals (Demo Credentials)
- **Admin:** `admin` / `admin123`
- **Faculty:** `faculty` / `faculty123`


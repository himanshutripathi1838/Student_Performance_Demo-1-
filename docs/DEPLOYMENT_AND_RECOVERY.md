# Deployment, Environment & Disaster Recovery Guide

## 1. Environment & Dependency Verification
- Verified runtime: **Python 3.14.6** (`C:\Users\singh\anaconda3\python.exe` — Anaconda 64-bit Windows build).
- Exact verified package versions (`pip install -r requirements.txt`):
  `streamlit==1.58.0`, `pandas==3.0.3`, `numpy==2.4.6`, `scikit-learn==1.9.0`, `xgboost==3.4.1`, `lightgbm==4.7.0`, `catboost==1.2.10`, `shap==0.54.1`, `plotly==6.7.0`, `joblib==1.5.3`, `openpyxl==3.1.5`, `werkzeug==3.1.6`, `SQLAlchemy==2.0.51`, `matplotlib==3.11.0` (`psycopg2-binary>=2.9.9` optional for PostgreSQL).
- Configure non-secret environment variables starting from `.env.example`.

## 2. Deployment Modes

### Mode A: Local Windows Single-Workstation Execution
```powershell
C:\Users\singh\anaconda3\python.exe -m streamlit run app.py --server.port 5000 --server.address 127.0.0.1 --server.headless true
```
- Binds strictly to loopback (`127.0.0.1:5000`).
- Persists SQLite DB in `data/streamlit_edupredict.db`, signed model bundles in `models/candidates/`, and the 256-bit HMAC anonymization key in `data/.secrets/student_anon.key` (`0o600` permissions + `.fingerprint`).

### Mode B: Local Institutional LAN Server (Windows / Linux)
- Bind to the campus subnet or internal reverse-proxy upstream (`--server.address 127.0.0.1` behind IIS/Nginx/Caddy).
- Set `EDUPREDICT_SECRET_KEY` and `EDUPREDICT_ANON_SECRET_KEY` via system environment variables or protected file storage (`EDUPREDICT_ANON_KEY_FILE`) outside the Git workspace.
- Protect `data/` and `models/` with host OS ACLs (`0700` directory, `0600` key file).

### Mode C: Future HTTPS Reverse-Proxy Production Deployment
- Place Nginx / Caddy / IIS with TLS 1.3 termination in front of Streamlit (`proxy_pass http://127.0.0.1:5000`, WebSocket `Upgrade` & `Connection: upgrade` enabled for `/_stcore/stream`).
- Optionally configure `DATABASE_URL=postgresql+psycopg2://...` after installing `psycopg2-binary` and validating schema migrations against the target PostgreSQL instance.

## 3. Backup & Disaster Recovery Procedure (`backend/backup_manager.py`)
Every valid recovery point must preserve **three synchronized assets** together:
1. **Database snapshot** (`database.db` via SQLite online `Connection.backup()` + `PRAGMA integrity_check == ok`).
2. **Versioned ML Artifacts** (`models/` directory preserving exact SHA-256 digests matching `ml_models.artifact_sha256`).
3. **Anonymization Secret Key & Fingerprint** (`data/.secrets/student_anon.key` and `.fingerprint`) so restored `S-<32HEX>` student codes remain consistent and never silently regenerate.

Example verified Python backup & restore commands:
```python
from backend.backup_manager import create_system_backup, verify_backup_integrity, restore_system_backup

res = create_system_backup("backups", label="pre_semester")
chk = verify_backup_integrity(res["backup_dir"])
assert chk["valid"]

# Disaster recovery into target paths:
restore_system_backup(
    res["backup_dir"],
    target_db_path="data/streamlit_edupredict.db",
    target_models_dir="models",
    target_key_path="data/.secrets/student_anon.key",
)
```

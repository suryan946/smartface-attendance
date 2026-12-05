# Deployment to GitHub

The project is Git-ready and can be deployed to GitHub in minutes.

## Steps

### 1. Create a new GitHub repository

- Go to https://github.com/new
- **Repository name**: `smartface-attendance` (or your choice)
- **Description**: "AI-powered face recognition attendance & login/logout management system"
- **Visibility**: Public (or Private if you prefer)
- **Do NOT** initialize with README, .gitignore, or license (we have them)
- Click **Create repository**

### 2. Add the remote and push

Replace `YOUR_USERNAME` with your actual GitHub username:

```powershell
cd path\to\face_attendance_system

git remote add origin https://github.com/YOUR_USERNAME/smartface-attendance.git
git branch -M main
git push -u origin main
```

Alternatively, if you use SSH keys:

```powershell
git remote add origin git@github.com:YOUR_USERNAME/smartface-attendance.git
git branch -M main
git push -u origin main
```

### 3. Verify

After pushing, visit:
```
https://github.com/YOUR_USERNAME/smartface-attendance
```

You should see all files, the README, and the git history.

---

## What's included in the GitHub release

| Component | Files | Status |
|---|---|---|
| **Core modules** | `modules/*.py` (7 engines) | ✅ Production-ready |
| **Database** | `database/schema.sql`, `db_connection.py` | ✅ Portable (SQLite/MySQL) |
| **Security** | `utils/security.py` (bcrypt + Fernet) | ✅ Tested |
| **UI** | `app.py` (Streamlit dashboard) | ✅ Running |
| **Tests** | `tests/test_system.py` (33 tests), `pipeline_smoke_test.py` | ✅ All passed |
| **Config** | `config.py` (all thresholds/paths) | ✅ Documented |
| **Models** | `models/*.onnx` (YuNet, SFace) | ✅ 72 MB total |
| **Documentation** | `README.md`, `models/model_instructions.md` | ✅ Comprehensive |

---

## GitHub features to set up (optional)

After pushing, consider adding these in GitHub's web UI:

### Topics (for discoverability)
- `face-recognition`
- `attendance-management`
- `deep-learning`
- `opencv`
- `streamlit`
- `python`

### License
- Recommend: **MIT** or **Apache-2.0** (choose in GitHub's UI: Settings → License)

### Branch protection (if collaborating)
- Settings → Branches → Add rule for `main`:
  - Require pull request reviews before merging
  - Require status checks (CI/CD pipelines can be added later)

---

## Cloning for others

After GitHub deployment, anyone can get the project:

```powershell
git clone https://github.com/YOUR_USERNAME/smartface-attendance.git
cd smartface-attendance
pip install -r requirements.txt
python database\db_connection.py  # init DB
python -m pytest tests\test_system.py -v
streamlit run app.py
```

---

## CI/CD suggestions (GitHub Actions)

To automate testing on every push, create `.github/workflows/test.yml`:

```yaml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-python@v4
        with:
          python-version: '3.11'
      - run: pip install -r requirements.txt
      - run: python -m pytest tests/test_system.py -v
```

(Windows runners have higher costs; use ubuntu-latest for the free tier.)

---

## Model files (72 MB)

The two pretrained ONNX models are **not** in the GitHub repo (too large for free tier).

**Solution**: They are automatically downloaded on first run, or manually:

```powershell
cd models
# See models/model_instructions.md for download URLs
```

**GitHub LFS** (Git Large File Storage) is optional if you want to store them in the repo; requires setup.

---

## Support

For issues, questions, or contributions:
- Use GitHub **Issues** for bug reports and feature requests
- Use **Pull Requests** for code contributions
- Keep README and DEPLOYMENT.md up-to-date as the project evolves

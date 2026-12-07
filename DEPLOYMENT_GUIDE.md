# Deploy to GitHub + Streamlit Cloud

## Part A — Put the project on GitHub (first time)
1. Install Git: https://git-scm.com/downloads, and create a free account at https://github.com.
2. On GitHub: **New repository** → name `smart-grid-attack-detection` → Public → **do not** tick "Add README" → Create.
3. Unzip this project. Open a terminal inside the folder and run:
```bash
git init
git add .
git commit -m "Smart grid cyber attack detection - corrected version"
git branch -M main
git remote add origin https://github.com/<your-username>/smart-grid-attack-detection.git
git push -u origin main
```
4. If Git asks for a password, use a **Personal Access Token** (GitHub → Settings → Developer settings → Tokens), not your account password.
5. Refresh the repo page — you should see all files. The `data/` CSVs are ~36 MB total (each file is under GitHub's 100 MB limit), so normal Git works.

**If the repo already exists** (e.g. your group already pushed code): `git clone <repo-url>`, copy these files in (replace `smart_grid_detector.py`), then
`git add . && git commit -m "Fix bugs, add docs" && git push`.

**Group project tip:** each teammate works on a branch and opens a Pull Request; or add teammates under Settings → Collaborators.

## Part B — Free live link with Streamlit Community Cloud
1. Go to https://share.streamlit.io and sign in with GitHub.
2. **Create app** → choose your repo, branch `main`, main file `smart_grid_detector.py`.
3. Advanced settings → Python **3.12**.
4. Click **Deploy**. First start takes a few minutes (installs packages and trains the models, ~600 MB RAM).
5. Copy the app URL and put it in your README and resume.

**Email alerts on the cloud:** App → Settings → Secrets, paste:
```
sender_email = "yourapp@gmail.com"
sender_app_password = "your-16-char-app-password"
```
Never put passwords in the code or push `.streamlit/secrets.toml`.

## Common errors
| Error | Fix |
|---|---|
| `ModuleNotFoundError` | package missing in `requirements.txt` |
| App very slow / out of memory | lower `n_estimators` in `train_all_models()` |
| `git push` rejected | `git pull --rebase origin main` then push again |
| Data files missing | keep the 4 CSVs in the `data/` folder with the exact names |

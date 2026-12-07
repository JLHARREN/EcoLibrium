# EcoLibrium

Ship force-equilibrium / performance prediction tool (Python). Sources in `src/`, test cases in `data/testcases/`.
`setup.py` creates the `PPPenv` venv and installs `requirements.txt`; `startJL.py` starts Jupyter Lab in it.

## Repository

- Remote: https://github.com/JLHARREN/EcoLibrium (branch `main`)
- `doc/` is **not** uploaded — excluded via `.gitignore` (also `PPPenv/`, `__pycache__/`, `.pytest_cache/`).
- `gh` CLI is not installed on this machine; use plain `git` (Git Credential Manager handles auth).

## Progress log

- 2026-12-07: `git init -b main`, added `.gitignore` and this file, initial commit of `src/`, `data/`,
  `setup.py`, `startJL.py`, `requirements.txt`; remote `origin` set and pushed to `main`.
  If the push did not complete, resume with: `git push -u origin main`.

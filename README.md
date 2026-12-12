# Real-Time Face Detection and Recognition for Access Control

## Run
1. Put one clear, front-facing photo per person in `people/` (file name = person's name, e.g. `Mainak.png`).
2. `python3 main.py`

`main.py` is the only entry point. It creates `.venv`, installs what is missing, loads `people/`,
and opens a window with the live camera. Press **Capture** -> the name (or Unknown) is shown ->
press **Next** for the next person. Each result is logged to `logs/YYYY-MM-DD.csv`.

Threshold: `THRESHOLD = 0.55` in `main.py` (0.6 is the library default, looser).

## Folders
- `main.py` the only entry point
- `people/` enrolment photos, `logs/` access logs
- `report/` project report (HTML, logo, PDF) and project brief

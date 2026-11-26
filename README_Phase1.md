# ProcureGuard AI — Phase 1: Inspect your CSV

This starter folder contains your original CSV (unchanged), a read-only Python inspection script, and an example report generated from your file.

## Set up in VS Code

1. Install Python 3.11 or 3.12 and VS Code with the Python extension.
2. Open the `ProcureGuard_AI` folder in VS Code (`File > Open Folder`).
3. Open a terminal (`Terminal > New Terminal`).
4. Create a virtual environment:
   - Windows: `py -3.11 -m venv .venv`
   - macOS/Linux: `python3 -m venv .venv`
5. Activate it:
   - Windows PowerShell: `.venv\Scripts\Activate.ps1`
   - Windows Command Prompt: `.venv\Scripts\activate.bat`
   - macOS/Linux: `source .venv/bin/activate`
6. Install dependencies: `python -m pip install -r requirements.txt`
7. Run Phase 1: `python inspect_dataset.py`

If your system uses `python3` instead of `python`, use `python3` in the commands.

The code reads only `dataset/Procurement KPI Analysis Dataset.csv`. It does NOT clean, overwrite, delete, or train on the dataset. We will begin Phase 2 only after your confirmation.

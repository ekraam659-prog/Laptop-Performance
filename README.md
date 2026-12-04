# Keraii — Laptop Performance Analysis

## Project files
- `keraii_app.py`: latest Streamlit interface (based on `keraii_app_fixed.py`).
- `agent_fixed.py`: intelligent-agent implementation loaded by the application.
- `laptop_performance(1).csv`: dataset used by the application.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run keraii_app.py
```

Keep the CSV file in the same folder as `keraii_app.py`.

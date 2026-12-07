# PartIQ AI – Intelligent Component & Bill of Materials Analytics

A portfolio prototype inspired by Atlas Copco's AI and Data Engineering working-student responsibilities. Not affiliated with Atlas Copco. All records and costs are synthetic, generated deterministically; no proprietary company data is included.

## Windows PowerShell setup
Extract the ZIP, open the PartIQ_AI folder (the folder containing requirements.txt), then run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run app.py
```

Open http://localhost:8501 if the browser does not open automatically. Python 3.10–3.12 recommended. If PowerShell blocks activation, use `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` and `.\.venv\Scripts\python.exe -m streamlit run app.py` instead. No API key, GPU or paid service needed.

## Demo walkthrough
1. Overview: 372 part records, 20 assemblies, 160 BOM lines and six suppliers.
2. Component search: choose P0001, look for D0001 (a deliberately reworded duplicate). Search any description and export candidates. Matching uses normalized character TF-IDF cosine similarity, fuzzy token matching and known technical attributes. Identical specifications are only candidates; a real engineering review is required.
3. Classification and attributes: try `aluminium housing 25 mm grade B`; inspect predicted category and extracted attributes. Unknown fields remain null.
4. BOM analytics: select A001 and inspect quantity × unit cost, supplier information, and downloadable line items. Single-level BOM only.
5. Cost estimation: choose component attributes to obtain an illustrative regression estimate.
6. Model validation: inspect group-held-out classification accuracy, macro F1, cost MAE, baseline MAE and R².
7. Data explorer: inspect the three source tables.

## Database integration
The dashboard uses CSV data by default. To create a local relational SQLite database, run `python database.py`. For a PostgreSQL demo database use `docker compose up -d`, then in PowerShell:

```powershell
$env:DATABASE_URL = 'postgresql+psycopg://partiq:partiq_demo@localhost:5432/partiq'
python database.py
```

The loader creates relational tables with keys and constraints and replaces existing tables named bom, parts, suppliers; use ONLY a dedicated disposable demo database. The dashboard does not query PostgreSQL directly. Demo credentials are local only.

## Architecture
CSV product master + purchasing/supplier records + assembly BOM → Python validation and normalization → technical attributes / ML classification / candidate matching → relational database export and BOM cost rollups / Random Forest regression → Streamlit UI.

## Validation and limitations
The split holds synthetic design groups together, preventing the deliberately copied rows from crossing the train/test boundary. Category names are present in descriptions, making classification unusually easy. Cost data follows a generated formula, so accuracy is not evidence of production readiness. Matching uses lexical TF-IDF rather than a pretrained semantic embedding model. No real ERP integration, live business stakeholder validation, engineering identity certification, multi-level BOM or production costing is claimed. Extend next with manufacturer part numbers, tolerances, approved substitutes, multilingual descriptions, actual historical quotations, semantic embeddings and user acceptance testing.

## CV wording after running and understanding the project
**PartIQ AI – Intelligent Component & BOM Analytics (Independent Portfolio Project)**
- Built a Python prototype integrating synthetic product, supplier and BOM data across 372 component records, 20 assemblies and six suppliers.
- Implemented component classification, rule-based technical attribute extraction, and candidate matching using TF-IDF cosine similarity, fuzzy matching and attribute comparisons.
- Developed BOM cost rollups and a Random Forest cost-estimation model; evaluated on held-out synthetic design groups against a median-cost baseline.
- Created an interactive Streamlit dashboard and relational database export for SQLite/PostgreSQL.

Technologies: Python, Pandas, scikit-learn, RapidFuzz, SQLAlchemy, SQL, SQLite, PostgreSQL, Streamlit, Plotly, Docker Compose, pytest.

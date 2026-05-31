# EDA Workflow

An AI-powered exploratory data analysis workflow that performs consistent, first-pass analysis of datasets using LangChain and LangGraph. The workflow runs a fixed set of analysis tools, uses an LLM to extract observations after each step, and synthesizes findings into a summary with actionable recommendations.

## How It Works

The workflow follows a sequential process:
1. **Analyze**: Runs a fixed set of predefined analysis tools on the dataset
2. **Observe**: After each tool, the LLM extracts concise observations from the results
3. **Synthesize**: Once all tools have run, the LLM summarizes findings and provides actionable recommendations

This approach combines deterministic pandas-based analysis with LLM-powered interpretation.

## Analysis Tools

The workflow runs eight deterministic pandas analysis tools, each followed by an LLM observation step, then synthesis and a written report.

| Step | Purpose | What it produces |
|------|---------|------------------|
| **profile_dataset** | Distributions | Row/column counts, numeric `describe()`, top categorical value counts |
| **analyze_missingness** | Completeness | Per-column missing counts/%, high-missing columns, complete row count |
| **validate_data_integrity** | Quality checks | Constant columns, placeholder/suspicious categorical values, empty strings |
| **detect_temporal_anomalies** | Time-series sanity | Date ranges, parse failures, daily volume spikes on datetime columns |
| **analyze_duplicates** | Uniqueness | Duplicate rows, per-column key uniqueness stats |
| **compute_aggregates** | Segment metrics | Group-by mean/sum/count for low-cardinality categoricals |
| **analyze_relationships** | Associations | Correlation matrix, strong pairs (\|r\| ≥ 0.5), strongest pair |
| **detect_outliers** | Extreme values | IQR bounds, outlier count/%, min/max per numeric column |

After analysis: **synthesize_findings** (LLM summary + recommendations) → **generate_report** writes:
- `reports/eda_report.txt` — full plain-text dump
- `reports/eda_executive_report.html` — CEO dashboard with KPI cards, tables, and charts (`reports/charts/*.png`)

### Graph flow

```
profile_dataset → observe → analyze_missingness → observe → validate_data_integrity → observe
→ detect_temporal_anomalies → observe → analyze_duplicates → observe → compute_aggregates → observe
→ analyze_relationships → observe → detect_outliers → observe
→ synthesize_findings → generate_report → END
```

You can extend the graph with additional nodes following the same pattern: pandas node → `extract_observations` → next tool.

## Setup

### Prerequisites

- **Python 3.10 or 3.11**
- **Poetry** (dependency manager)
- **OpenAI API Key**

### Installation Steps

1. **Install Poetry** (if not already installed):
   
   **Windows (PowerShell)**:
   ```powershell
   (Invoke-WebRequest -Uri https://install.python-poetry.org -UseBasicParsing).Content | py -
   ```
   
   **macOS/Linux**:
   ```bash
   curl -sSL https://install.python-poetry.org | python3 -
   ```
   
   After installation, restart your terminal. If `poetry` command is not found:
   - **Windows**: Add `%APPDATA%\Python\Scripts` to your system PATH
   - **macOS/Linux**: Add `export PATH="$HOME/.local/bin:$PATH"` to your `~/.bashrc` or `~/.zshrc`

2. **Install dependencies**:
   ```bash
   poetry install
   ```
   
   Or with pip:
   ```bash
   pip install -r requirements.txt
   ```
   
   This installs the workflow stack (LangGraph, LangChain, pandas) and **matplotlib** for chart generation in the HTML report.

3. **Set up your OpenAI API key**:
   
   **Windows**:
   ```powershell
   copy .env.example .env
   ```
   
   **macOS/Linux**:
   ```bash
   cp .env .env
   ```
   
   Then edit `.env` and add your OpenAI API key:
   ```
   OPENAI_API_KEY=sk-your-key-here
   ```

### Multiple Python Versions?

If you have multiple Python versions installed and want to use a specific one:

```bash
# Tell Poetry which Python to use
poetry env use python3.11  # or python3.10

# Then install dependencies
poetry install
```

Poetry will create a virtual environment with your chosen Python version.

## Usage

### Python API

```python
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from eda_workflow.eda_workflow import EDAWorkflow

load_dotenv()

# Initialize the workflow with an LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
workflow = EDAWorkflow(model=llm)

# Run analysis on a dataset
workflow.invoke_workflow("data/cafe_sales.csv")

# Retrieve results
summary = workflow.get_summary()              # str
recommendations = workflow.get_recommendations()  # list[str]
observations = workflow.get_observations()    # dict[str, list[str]]
results = workflow.get_results()              # dict
```

### Running the Example

```bash
poetry run python example_usage.py
```

This runs a full analysis on the sample dataset and prints the results for each step.

## Project Structure

```
eda-agent/
├── data/
│   └── cafe_sales.csv             # Sample dataset
├── eda_workflow/
│   ├── __init__.py
│   ├── eda_workflow.py             # Main workflow class and graph
│   └── prompts/                   # LLM prompt templates
│       ├── extract_observations_system.txt
│       ├── extract_observations_human.txt
│       ├── synthesize_findings_system.txt
│       └── synthesize_findings_human.txt
├── .env.example                   # Environment variable template
├── example_usage.py               # Example script
├── pyproject.toml                 # Dependencies configuration
├── poetry.lock                    # Locked dependency versions
└── README.md
```

**Important**: The `poetry.lock` file is committed to ensure all users get identical, tested dependency versions.
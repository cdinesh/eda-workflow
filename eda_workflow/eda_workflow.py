import logging
import os
import warnings
from typing import Optional, TypedDict

import pandas as pd
from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

from eda_workflow.executive_report import build_executive_html, build_plain_text_report

logger = logging.getLogger(__name__)
WORKFLOW_NAME = "eda_workflow"
LOG_PATH = os.path.join(os.getcwd(), "logs/")
PROMPTS_DIR = os.path.join(os.path.dirname(__file__), "prompts")


def load_prompt(filename: str) -> str:
    """Load a prompt template from the prompts directory."""
    prompt_path = os.path.join(PROMPTS_DIR, filename)
    with open(prompt_path, "r") as f:
        return f.read()


def _parse_datetime_column(series: pd.Series) -> pd.Series:
    """Parse datetimes using explicit formats first to avoid pandas inference warnings."""
    if series.empty:
        return pd.to_datetime(series, errors="coerce")

    for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%m/%d/%Y", "%d/%m/%Y"):
        parsed = pd.to_datetime(series, format=fmt, errors="coerce")
        if parsed.notna().mean() >= 0.8:
            return parsed

    try:
        return pd.to_datetime(series, format="ISO8601", errors="coerce")
    except (ValueError, TypeError):
        pass

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Could not infer format",
            category=UserWarning,
        )
        return pd.to_datetime(series, errors="coerce")


def _infer_datetime_columns(df: pd.DataFrame) -> list[str]:
    """Infer datetime columns from names or parseable object values."""
    date_name_hints = ("date", "time", "timestamp", "datetime")
    datetime_columns = []
    for col in df.columns:
        if any(hint in col.lower() for hint in date_name_hints):
            datetime_columns.append(col)
            continue
        if df[col].dtype == "object":
            parsed = _parse_datetime_column(df[col])
            if parsed.notna().mean() > 0.8:
                datetime_columns.append(col)
    return datetime_columns


def _infer_id_like_columns(df: pd.DataFrame) -> list[str]:
    """Infer identifier-like columns from naming conventions."""
    return [
        col
        for col in df.columns
        if "id" in col.lower() or col.lower().endswith("_id")
    ]


class EDAWorkflow:
    """
    Exploratory Data Analysis workflow that performs consistent, first-pass analysis of datasets.
    
    Uses a fixed set of predefined analysis tools to produce structured, tabular outputs.
    Operates sequentially and deterministically through baseline EDA steps.
    
    Parameters
    ----------
    model : LLM, optional
        Language model for synthesizing findings.
    log : bool, default=False
        Whether to save analysis results to a file.
    log_path : str, optional
        Directory for log files.
    checkpointer : Checkpointer, optional
        LangGraph checkpointer for saving workflow state.
    
    Attributes
    ----------
    response : dict or None
        Stores the full response after invoke_workflow() is called.
    """
    
    def __init__(
        self,
        model=None,
        log=False,
        log_path=None,
        checkpointer: Optional[object] = None
    ):
        self.model = model
        self.log = log
        self.log_path = log_path
        self.checkpointer = checkpointer
        self.response = None
        self._compiled_graph = make_eda_baseline_workflow(
            model=model,
            log=log,
            log_path=log_path,
            checkpointer=checkpointer
        )
    
    def invoke_workflow(self, filepath: str, **kwargs):
        """
        Run EDA analysis on the provided dataset.
        
        Parameters
        ----------
        filepath : str
            Path to the dataset file.
        **kwargs
            Additional arguments passed to the underlying graph invoke method.
        
        Returns
        -------
        None
            Results are stored in self.response and accessed via getter methods.
        """
        df = pd.read_csv(filepath)
        
        response = self._compiled_graph.invoke({
            "dataframe": df.to_dict(),
            "results": {},
            "observations": {},
            "current_step": "",
            "summary": "",
            "recommendations": [],
            "report": "",
            "report_path": "",
            "report_html": "",
            "report_html_path": "",
        }, **kwargs)
        
        self.response = response
        return None
    
    def get_summary(self):
        """Retrieves the analysis summary."""
        if self.response:
            return self.response.get("summary")
    
    def get_recommendations(self):
        """Retrieves the recommendations."""
        if self.response:
            return self.response.get("recommendations")
    
    def get_results(self):
        """Retrieves the full analysis results."""
        if self.response:
            return self.response.get("results")
    
    def get_observations(self):
        """Retrieves all observations from analysis steps."""
        if self.response:
            return self.response.get("observations")

    def get_report(self):
        """Retrieves the generated EDA report text."""
        if self.response:
            return self.response.get("report")

    def get_report_path(self):
        """Retrieves the file path of the generated plain-text EDA report."""
        if self.response:
            return self.response.get("report_path")

    def get_report_html(self):
        """Retrieves the generated executive HTML report."""
        if self.response:
            return self.response.get("report_html")

    def get_report_html_path(self):
        """Retrieves the file path of the executive HTML report."""
        if self.response:
            return self.response.get("report_html_path")


def make_eda_baseline_workflow(
    model=None,
    log=False,
    log_path=None,
    checkpointer: Optional[object] = None
):
    """
    Factory function that creates a compiled LangGraph workflow for baseline EDA.
    
    Performs automated first-pass analysis with fixed analysis steps.
    
    Parameters
    ----------
    model : LLM, optional
        Language model for synthesizing findings.
    log : bool, default=False
        Whether to save analysis results to a file.
    log_path : str, optional
        Directory for log files.
    checkpointer : Checkpointer, optional
        LangGraph checkpointer for saving workflow state.
    
    Returns
    -------
    CompiledStateGraph
        Compiled LangGraph workflow ready to process EDA requests.
    """
    if log:
        if log_path is None:
            log_path = LOG_PATH
        if not os.path.exists(log_path):
            os.makedirs(log_path)
    
    class EDAState(TypedDict):
        dataframe: dict
        results: dict
        observations: dict[str, list[str]]
        current_step: str
        summary: str
        recommendations: list[str]
        report: str
        report_path: str
        report_html: str
        report_html_path: str

    def profile_dataset_node(state: EDAState):
        """Generate dataset profile with basic statistics."""
        logger.info("Profiling dataset")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})
        
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        
        profile = {
            "shape": {"rows": len(df), "columns": len(df.columns)},
            "columns": df.columns.tolist(),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "numeric_columns": numeric_cols,
            "categorical_columns": categorical_cols,
            "numeric_summary": (
                df[numeric_cols].describe().to_dict() if numeric_cols else {}
            ),
            "categorical_summary": {
                col: df[col].value_counts().head(10).to_dict()
                for col in categorical_cols
            },
        }
        
        results["profile_dataset"] = profile
        
        return {
            "current_step": "profile_dataset",
            "results": results,
        }
    
    def analyze_missingness_node(state: EDAState):
        """Analyze missing values in the dataset."""
        logger.info("Analyzing missingness")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})
        
        missing_count = df.isnull().sum().to_dict()
        missing_pct = (
            (df.isnull().sum() / len(df) * 100).round(2).to_dict()
        )
        
        high_missing = {col: pct for col, pct in missing_pct.items() if pct > 20}
        
        missingness = {
            "total_rows": len(df),
            "missing_count": missing_count,
            "missing_percentage": missing_pct,
            "high_missing_columns": high_missing,
            "complete_rows": int(df.dropna().shape[0]),
            "complete_rows_pct": (
                round(df.dropna().shape[0] / len(df) * 100, 2)
                if len(df) > 0 else 0
            ),
        }
        
        results["analyze_missingness"] = missingness
        
        return {
            "current_step": "analyze_missingness",
            "results": results,
        }

    def validate_data_integrity_node(state: EDAState):
        """Validate general data quality (constants, placeholders, empty values)."""
        logger.info("Validating data integrity")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})

        total_rows = len(df)
        constant_columns = [
            col for col in df.columns if df[col].nunique(dropna=False) <= 1
        ]

        placeholder_tokens = {"unknown", "error", "null", "n/a", "na", ""}
        suspicious_values = {}
        for col in df.select_dtypes(include=["object", "category"]).columns:
            matches = df[col].astype(str).str.lower().isin(placeholder_tokens)
            if matches.any():
                suspicious_values[col] = int(matches.sum())

        integrity = {
            "total_rows": total_rows,
            "constant_columns": constant_columns,
            "suspicious_value_counts": suspicious_values,
            "empty_string_counts": {
                col: int((df[col].astype(str).str.strip() == "").sum())
                for col in df.select_dtypes(include=["object"]).columns
            },
        }

        results["validate_data_integrity"] = integrity

        return {
            "current_step": "validate_data_integrity",
            "results": results,
        }

    def detect_temporal_anomalies_node(state: EDAState):
        """Detect date-range issues and volume spikes on datetime columns."""
        logger.info("Detecting temporal anomalies")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})

        datetime_columns = _infer_datetime_columns(df)

        by_column = {}
        for col in datetime_columns:
            parsed = _parse_datetime_column(df[col])
            valid = parsed.dropna()
            if len(valid) == 0:
                by_column[col] = {"status": "no_valid_dates"}
                continue

            daily_counts = valid.dt.date.value_counts()
            median_daily = float(daily_counts.median())
            spike_threshold = max(median_daily * 3, median_daily + 10)
            spike_dates = daily_counts[daily_counts > spike_threshold].head(5)

            by_column[col] = {
                "min_date": str(valid.min().date()),
                "max_date": str(valid.max().date()),
                "invalid_parse_count": int(parsed.isna().sum()),
                "unique_days": int(valid.dt.date.nunique()),
                "median_transactions_per_day": round(median_daily, 2),
                "spike_dates": {
                    str(date): int(count) for date, count in spike_dates.items()
                },
            }

        temporal = {
            "datetime_columns": datetime_columns,
            "by_column": by_column,
        }

        results["detect_temporal_anomalies"] = temporal

        return {
            "current_step": "detect_temporal_anomalies",
            "results": results,
        }

    def analyze_duplicates_node(state: EDAState):
        """Detect duplicate rows and duplicate values in identifier-like columns."""
        logger.info("Analyzing duplicates")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})

        total_rows = len(df)
        duplicate_row_count = int(df.duplicated().sum()) if total_rows else 0

        id_like_columns = _infer_id_like_columns(df)
        columns_to_check = id_like_columns or df.columns.tolist()

        column_duplicates = {}
        for col in columns_to_check:
            unique_count = int(df[col].nunique(dropna=False))
            col_duplicate_row_count = int(df.duplicated(subset=[col]).sum())
            column_duplicates[col] = {
                "unique_count": unique_count,
                "duplicate_row_count": col_duplicate_row_count,
                "duplicate_row_pct": (
                    round(col_duplicate_row_count / total_rows * 100, 2) if total_rows else 0
                ),
                "is_unique_key": unique_count == total_rows and total_rows > 0,
            }

        duplicates = {
            "total_rows": total_rows,
            "duplicate_row_count": duplicate_row_count,
            "duplicate_row_pct": (
                round(duplicate_row_count / total_rows * 100, 2) if total_rows else 0
            ),
            "columns_checked": columns_to_check,
            "column_duplicates": column_duplicates,
        }

        results["analyze_duplicates"] = duplicates

        return {
            "current_step": "analyze_duplicates",
            "results": results,
        }

    def detect_outliers_node(state: EDAState):
        """Detect numeric outliers using the IQR (1.5×) rule."""
        logger.info("Detecting outliers")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})

        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        total_rows = len(df)

        by_column = {}
        columns_with_outliers = []

        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) == 0:
                continue

            q1 = float(series.quantile(0.25))
            q3 = float(series.quantile(0.75))
            iqr = q3 - q1
            lower_bound = round(q1 - 1.5 * iqr, 2)
            upper_bound = round(q3 + 1.5 * iqr, 2)

            outlier_mask = (series < lower_bound) | (series > upper_bound)
            outlier_count = int(outlier_mask.sum())
            outlier_pct = round(outlier_count / total_rows * 100, 2) if total_rows else 0

            col_result = {
                "q1": round(q1, 2),
                "q3": round(q3, 2),
                "iqr": round(iqr, 2),
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
                "outlier_count": outlier_count,
                "outlier_pct": outlier_pct,
            }

            if outlier_count > 0:
                col_result["outlier_min"] = round(float(series[outlier_mask].min()), 2)
                col_result["outlier_max"] = round(float(series[outlier_mask].max()), 2)
                columns_with_outliers.append(col)

            by_column[col] = col_result

        outliers = {
            "total_rows": total_rows,
            "numeric_columns": numeric_cols,
            "method": "IQR (1.5 × IQR beyond Q1/Q3)",
            "by_column": by_column,
            "columns_with_outliers": columns_with_outliers,
        }

        results["detect_outliers"] = outliers

        return {
            "current_step": "detect_outliers",
            "results": results,
        }
    
    def compute_aggregates_node(state: EDAState):
        """Compute group-by aggregates on key categorical columns."""
        logger.info("Computing aggregates")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})

        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

        group_columns = [
            col
            for col in categorical_cols
            if 1 < df[col].nunique(dropna=True) <= 20
        ]

        by_group = {}
        for group_col in group_columns[:3]:
            col_stats = {}
            for group_value, group_df in df.groupby(group_col, dropna=False):
                stats = {}
                for num_col in numeric_cols:
                    series = group_df[num_col].dropna()
                    stats[num_col] = {
                        "mean": round(float(series.mean()), 2) if len(series) else None,
                        "sum": round(float(series.sum()), 2) if len(series) else None,
                        "count": int(series.count()),
                    }
                col_stats[str(group_value)] = stats
            by_group[group_col] = col_stats

        top_groups = {}
        for group_col in group_columns[:3]:
            if group_col not in by_group:
                continue
            ranked = sorted(
                by_group[group_col].items(),
                key=lambda item: sum(
                    metric.get("count", 0)
                    for metric in item[1].values()
                    if isinstance(metric, dict)
                ),
                reverse=True,
            )
            top_groups[group_col] = [name for name, _ in ranked[:5]]

        aggregates = {
            "group_columns": group_columns,
            "numeric_columns": numeric_cols,
            "by_group": by_group,
            "top_groups_by_volume": top_groups,
        }

        results["compute_aggregates"] = aggregates

        return {
            "current_step": "compute_aggregates",
            "results": results,
        }

    def analyze_relationships_node(state: EDAState):
        """Analyze correlations and linear relationships between numeric variables."""
        logger.info("Analyzing relationships")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})

        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

        if len(numeric_cols) < 2:
            relationships = {
                "numeric_columns": numeric_cols,
                "correlation_matrix": {},
                "strong_correlations": [],
                "highest_correlation_pair": None,
            }
        else:
            corr = df[numeric_cols].corr().round(3)
            correlation_matrix = {
                col: {
                    other: (
                        None if pd.isna(corr.loc[col, other]) else float(corr.loc[col, other])
                    )
                    for other in numeric_cols
                }
                for col in numeric_cols
            }

            strong_correlations = []
            highest_pair = None
            highest_abs = -1.0

            for i, col1 in enumerate(numeric_cols):
                for col2 in numeric_cols[i + 1 :]:
                    value = corr.loc[col1, col2]
                    if pd.isna(value):
                        continue
                    r = float(value)
                    abs_r = abs(r)
                    if abs_r >= 0.5:
                        strong_correlations.append(
                            {
                                "column_1": col1,
                                "column_2": col2,
                                "correlation": r,
                            }
                        )
                    if abs_r > highest_abs:
                        highest_abs = abs_r
                        highest_pair = {
                            "column_1": col1,
                            "column_2": col2,
                            "correlation": r,
                        }

            strong_correlations.sort(
                key=lambda pair: abs(pair["correlation"]), reverse=True
            )

            relationships = {
                "numeric_columns": numeric_cols,
                "correlation_matrix": correlation_matrix,
                "strong_correlations": strong_correlations,
                "highest_correlation_pair": highest_pair,
            }

        results["analyze_relationships"] = relationships

        return {
            "current_step": "analyze_relationships",
            "results": results,
        }

    def extract_observations_node(state: EDAState):
        """Extract observations from the latest analysis results using LLM."""
        logger.info("Extracting observations")
        
        current_step = state.get("current_step", "")
        results = state.get("results", {})
        observations = state.get("observations", {})
        
        if model is None or not current_step or current_step not in results:
            return {"observations": observations}
        
        step_results = results.get(current_step, {})
        
        class ObservationOutput(BaseModel):
            observations: list[str] = Field(description="1-2 concise, actionable observations")
        
        observation_prompt = ChatPromptTemplate.from_messages([
            ("system", load_prompt("extract_observations_system.txt")),
            ("human", load_prompt("extract_observations_human.txt")),
        ])
        
        chain = observation_prompt | model.with_structured_output(ObservationOutput)
        response = chain.invoke({
            "step_name": current_step.replace("_", " ").title(),
            "results": str(step_results)
        })
        
        observations[current_step] = response.observations
        
        return {
            "observations": observations,
        }
    
    def synthesize_findings_node(state: EDAState):
        """Synthesize accumulated findings into summary and recommendations."""
        logger.info("Synthesizing findings")
        
        observations = state.get("observations", {})

        if model is None:
            return {
                "summary": "No LLM provided for synthesis",
                "recommendations": [],
            }
        
        class SynthesisOutput(BaseModel):
            summary: str = Field(description="A concise 2-3 sentence summary of key findings")
            recommendations: list[str] = Field(description="3-5 actionable recommendations")
        
        all_observations = []
        for step_name, step_obs in observations.items():
            all_observations.append(f"\n{step_name.replace('_', ' ').title()}:")
            for obs in step_obs:
                all_observations.append(f"  - {obs}")
        
        observations_text = "\n".join(all_observations)
        
        synthesis_prompt = ChatPromptTemplate.from_messages([
            ("system", load_prompt("synthesize_findings_system.txt")),
            ("human", load_prompt("synthesize_findings_human.txt")),
        ])
        
        chain = synthesis_prompt | model.with_structured_output(SynthesisOutput)
        response = chain.invoke({"observations": observations_text})
        
        return {
            "summary": response.summary,
            "recommendations": response.recommendations,
        }

    def generate_report_node(state: EDAState):
        """Write plain-text and executive HTML reports with tables and charts."""
        logger.info("Generating report")
        results = state.get("results", {})
        observations = state.get("observations", {})
        summary = state.get("summary", "")
        recommendations = state.get("recommendations", [])

        report_text = build_plain_text_report(
            results, observations, summary, recommendations
        )

        report_dir = os.path.join(os.getcwd(), "reports")
        charts_dir = os.path.join(report_dir, "charts")
        os.makedirs(charts_dir, exist_ok=True)

        report_html, _ = build_executive_html(
            results, observations, summary, recommendations, charts_dir
        )

        report_path = os.path.join(report_dir, "eda_report.txt")
        report_html_path = os.path.join(report_dir, "eda_executive_report.html")

        with open(report_path, "w") as f:
            f.write(report_text)
        with open(report_html_path, "w") as f:
            f.write(report_html)

        return {
            "report": report_text,
            "report_path": report_path,
            "report_html": report_html,
            "report_html_path": report_html_path,
        }
    

    workflow = StateGraph(EDAState)
    
    workflow.add_node("profile_dataset", profile_dataset_node)
    workflow.add_node("extract_observations_1", extract_observations_node)
    workflow.add_node("analyze_missingness", analyze_missingness_node)
    workflow.add_node("extract_observations_2", extract_observations_node)
    workflow.add_node("validate_data_integrity", validate_data_integrity_node)
    workflow.add_node("extract_observations_3", extract_observations_node)
    workflow.add_node("detect_temporal_anomalies", detect_temporal_anomalies_node)
    workflow.add_node("extract_observations_4", extract_observations_node)
    workflow.add_node("analyze_duplicates", analyze_duplicates_node)
    workflow.add_node("extract_observations_5", extract_observations_node)
    workflow.add_node("compute_aggregates", compute_aggregates_node)
    workflow.add_node("extract_observations_6", extract_observations_node)
    workflow.add_node("analyze_relationships", analyze_relationships_node)
    workflow.add_node("extract_observations_7", extract_observations_node)
    workflow.add_node("detect_outliers", detect_outliers_node)
    workflow.add_node("extract_observations_8", extract_observations_node)
    workflow.add_node("synthesize_findings", synthesize_findings_node)
    workflow.add_node("generate_report", generate_report_node)

    workflow.set_entry_point("profile_dataset")

    workflow.add_edge("profile_dataset", "extract_observations_1")
    workflow.add_edge("extract_observations_1", "analyze_missingness")
    workflow.add_edge("analyze_missingness", "extract_observations_2")
    workflow.add_edge("extract_observations_2", "validate_data_integrity")
    workflow.add_edge("validate_data_integrity", "extract_observations_3")
    workflow.add_edge("extract_observations_3", "detect_temporal_anomalies")
    workflow.add_edge("detect_temporal_anomalies", "extract_observations_4")
    workflow.add_edge("extract_observations_4", "analyze_duplicates")
    workflow.add_edge("analyze_duplicates", "extract_observations_5")
    workflow.add_edge("extract_observations_5", "compute_aggregates")
    workflow.add_edge("compute_aggregates", "extract_observations_6")
    workflow.add_edge("extract_observations_6", "analyze_relationships")
    workflow.add_edge("analyze_relationships", "extract_observations_7")
    workflow.add_edge("extract_observations_7", "detect_outliers")
    workflow.add_edge("detect_outliers", "extract_observations_8")
    workflow.add_edge("extract_observations_8", "synthesize_findings")
    workflow.add_edge("synthesize_findings", "generate_report")
    workflow.add_edge("generate_report", END)

    app = workflow.compile(checkpointer=checkpointer, name=WORKFLOW_NAME)
    
    return app

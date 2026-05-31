"""Build CEO-friendly HTML reports with tables and charts from EDA workflow state."""

from __future__ import annotations

import base64
import html
import logging
import os
import re
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)

_CHART_DIR_NAME = "charts"
_CHART_DEFINITIONS = [
    ("revenue_by_item.png", "revenue_by_item", "Revenue by product"),
    ("volume_by_item.png", "volume_by_item", "Top products by volume"),
    ("correlations.png", "correlations", "Strongest numeric relationships"),
]

_OBSERVATION_STEP_ORDER = [
    "profile_dataset",
    "analyze_missingness",
    "validate_data_integrity",
    "detect_temporal_anomalies",
    "analyze_duplicates",
    "compute_aggregates",
    "analyze_relationships",
    "detect_outliers",
]

_STEP_STYLES = {
    "profile_dataset": ("#2563eb", "Profile"),
    "analyze_missingness": ("#0891b2", "Missingness"),
    "validate_data_integrity": ("#d97706", "Integrity"),
    "detect_temporal_anomalies": ("#7c3aed", "Temporal"),
    "analyze_duplicates": ("#059669", "Duplicates"),
    "compute_aggregates": ("#0d9488", "Aggregates"),
    "analyze_relationships": ("#4f46e5", "Relationships"),
    "detect_outliers": ("#dc2626", "Outliers"),
}


def _esc(value: Any) -> str:
    return html.escape(str(value))


def _records_table(records: list[dict], columns: list[str]) -> str:
    if not records:
        return "<p class='muted'>No data</p>"
    header = "".join(f"<th>{_esc(col)}</th>" for col in columns)
    rows = []
    for record in records:
        cells = "".join(f"<td>{_esc(record.get(col, ''))}</td>" for col in columns)
        rows.append(f"<tr>{cells}</tr>")
    return f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def _extract_kpis(results: dict) -> list[dict]:
    profile = results.get("profile_dataset", {})
    missing = results.get("analyze_missingness", {})
    duplicates = results.get("analyze_duplicates", {})
    integrity = results.get("validate_data_integrity", {})

    shape = profile.get("shape", {})
    rows = shape.get("rows", "—")
    cols = shape.get("columns", "—")

    kpis = [
        {"label": "Transactions", "value": f"{rows:,}" if isinstance(rows, int) else rows},
        {"label": "Columns", "value": cols},
        {
            "label": "Complete rows",
            "value": f"{missing.get('complete_rows_pct', 0)}%",
        },
        {
            "label": "Duplicate rows",
            "value": f"{duplicates.get('duplicate_row_pct', 0)}%",
        },
        {
            "label": "Data quality flags",
            "value": sum(integrity.get("suspicious_value_counts", {}).values()),
        },
    ]
    return kpis


def _revenue_by_item_rows(results: dict) -> list[dict]:
    aggregates = results.get("compute_aggregates", {})
    by_group = aggregates.get("by_group", {}).get("Item", {})
    rows = []
    for item, metrics in by_group.items():
        total_spent = metrics.get("Total Spent", {})
        quantity = metrics.get("Quantity", {})
        rows.append(
            {
                "Item": item,
                "Transactions": quantity.get("count", "—"),
                "Avg quantity": quantity.get("mean", "—"),
                "Total revenue": f"${total_spent.get('sum', 0):,.0f}"
                if total_spent.get("sum") is not None
                else "—",
                "Avg ticket": f"${total_spent.get('mean', 0):,.2f}"
                if total_spent.get("mean") is not None
                else "—",
            }
        )
    rows.sort(
        key=lambda row: float(str(row["Total revenue"]).replace("$", "").replace(",", "") or 0),
        reverse=True,
    )
    return rows


def _correlation_rows(results: dict) -> list[dict]:
    relationships = results.get("analyze_relationships", {})
    rows = []
    for pair in relationships.get("strong_correlations", []):
        rows.append(
            {
                "Variable A": pair.get("column_1"),
                "Variable B": pair.get("column_2"),
                "Correlation": pair.get("correlation"),
            }
        )
    if not rows and relationships.get("highest_correlation_pair"):
        pair = relationships["highest_correlation_pair"]
        rows.append(
            {
                "Variable A": pair.get("column_1"),
                "Variable B": pair.get("column_2"),
                "Correlation": pair.get("correlation"),
            }
        )
    return rows


def _missingness_rows(results: dict) -> list[dict]:
    missing = results.get("analyze_missingness", {})
    return [
        {
            "Column": col,
            "Missing %": f"{missing.get('missing_percentage', {}).get(col, 0)}%",
        }
        for col in missing.get("missing_count", {})
    ]


def _generate_charts(results: dict, charts_dir: str) -> dict[str, str]:
    """Generate PNG charts; returns map of chart_id -> filename."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed; using CSS charts or existing PNGs")
        return {}

    os.makedirs(charts_dir, exist_ok=True)
    chart_paths: dict[str, str] = {}

    try:
        revenue_rows = _revenue_by_item_rows(results)
        if revenue_rows:
            items = [row["Item"] for row in revenue_rows]
            totals = [
                float(str(row["Total revenue"]).replace("$", "").replace(",", ""))
                for row in revenue_rows
            ]
            fig, ax = plt.subplots(figsize=(9, 4.5))
            ax.barh(items[::-1], totals[::-1], color="#2563eb")
            ax.set_xlabel("Total revenue ($)")
            ax.set_title("Revenue by product")
            fig.tight_layout()
            path = os.path.join(charts_dir, "revenue_by_item.png")
            fig.savefig(path, dpi=120)
            plt.close(fig)
            chart_paths["revenue_by_item"] = os.path.basename(path)

        profile = results.get("profile_dataset", {})
        item_counts = profile.get("categorical_summary", {}).get("Item", {})
        if item_counts:
            top = sorted(item_counts.items(), key=lambda x: x[1], reverse=True)[:8]
            labels, values = zip(*top)
            fig, ax = plt.subplots(figsize=(9, 4.5))
            ax.bar(labels, values, color="#0d9488")
            ax.set_ylabel("Transaction count")
            ax.set_title("Top products by volume")
            plt.xticks(rotation=35, ha="right")
            fig.tight_layout()
            path = os.path.join(charts_dir, "volume_by_item.png")
            fig.savefig(path, dpi=120)
            plt.close(fig)
            chart_paths["volume_by_item"] = os.path.basename(path)

        corr_rows = _correlation_rows(results)
        if corr_rows:
            labels = [
                f"{row['Variable A']} / {row['Variable B']}" for row in corr_rows[:5]
            ]
            values = [float(row["Correlation"]) for row in corr_rows[:5]]
            colors = ["#16a34a" if v >= 0 else "#dc2626" for v in values]
            fig, ax = plt.subplots(figsize=(9, 3.5))
            ax.barh(labels[::-1], values[::-1], color=colors[::-1])
            ax.set_xlim(-1, 1)
            ax.set_title("Strongest numeric relationships")
            ax.axvline(0, color="#94a3b8", linewidth=0.8)
            fig.tight_layout()
            path = os.path.join(charts_dir, "correlations.png")
            fig.savefig(path, dpi=120)
            plt.close(fig)
            chart_paths["correlations"] = os.path.basename(path)
    except Exception as exc:
        logger.warning("Chart generation failed: %s", exc)

    return chart_paths


def _css_horizontal_bars(title: str, labels: list[str], values: list[float]) -> str:
    """Pure HTML/CSS horizontal bar chart (no matplotlib)."""
    max_val = max(values) if values else 1
    rows = []
    for label, val in zip(labels, values):
        width = round(100 * val / max_val, 1) if max_val else 0
        display = f"{val:,.0f}" if val >= 100 else f"{val:.2f}"
        rows.append(
            f"""
        <div class="bar-row">
          <span class="bar-label">{_esc(label)}</span>
          <div class="bar-track"><div class="bar-fill" style="width:{width}%"></div></div>
          <span class="bar-value">{_esc(display)}</span>
        </div>"""
        )
    return f"""
    <div class="chart-card css-chart">
      <h3>{_esc(title)}</h3>
      {''.join(rows)}
    </div>"""


def _build_css_fallback_charts(results: dict) -> str:
    """Build in-browser CSS charts when PNGs are unavailable."""
    blocks = []

    revenue_rows = _revenue_by_item_rows(results)[:8]
    if revenue_rows:
        labels = [row["Item"] for row in revenue_rows]
        values = [
            float(str(row["Total revenue"]).replace("$", "").replace(",", ""))
            for row in revenue_rows
        ]
        blocks.append(_css_horizontal_bars("Revenue by product", labels, values))

    profile = results.get("profile_dataset", {})
    item_counts = profile.get("categorical_summary", {}).get("Item", {})
    if item_counts:
        top = sorted(item_counts.items(), key=lambda x: x[1], reverse=True)[:8]
        labels, values = zip(*top)
        blocks.append(
            _css_horizontal_bars("Top products by volume", list(labels), list(values))
        )

    corr_rows = _correlation_rows(results)
    if corr_rows:
        labels = [f"{r['Variable A']} / {r['Variable B']}" for r in corr_rows[:5]]
        values = [abs(float(r["Correlation"])) for r in corr_rows[:5]]
        blocks.append(
            _css_horizontal_bars("Correlation strength (|r|)", labels, values)
        )

    return "".join(blocks)


def _build_chart_blocks_html(
    chart_paths: dict[str, str], charts_dir: str, results: dict
) -> str:
    """Embed PNG charts as base64, or fall back to CSS bar charts."""
    os.makedirs(charts_dir, exist_ok=True)
    blocks = []

    for filename, chart_id, title in _CHART_DEFINITIONS:
        path = os.path.join(charts_dir, chart_paths.get(chart_id, filename))
        if not os.path.isfile(path):
            path = os.path.join(charts_dir, filename)
        if not os.path.isfile(path):
            continue
        with open(path, "rb") as image_file:
            encoded = base64.b64encode(image_file.read()).decode("ascii")
        blocks.append(
            f"""
        <div class="chart-card">
          <h3>{_esc(title)}</h3>
          <img src="data:image/png;base64,{encoded}" alt="{_esc(title)}"/>
        </div>"""
        )

    if blocks:
        return "".join(blocks)

    css_charts = _build_css_fallback_charts(results)
    return css_charts or "<p class='muted'>No visualization data available.</p>"


def _classify_observation(text: str) -> str:
    """Classify LLM observation tone for visual styling."""
    lower = text.lower()
    warning_words = (
        "issue", "investigate", "suspicious", "error", "unknown", "spike",
        "warranting", "potential data quality", "may suggest", "need addressing",
        "need further", "consider reviewing",
    )
    success_words = (
        "no missing", "no duplicate", "no outliers", "no invalid",
        "100%", "complete", "unique key", "clean dataset", "good data quality",
        "free of empty", "confirming",
    )
    if any(word in lower for word in warning_words):
        return "warning"
    if any(word in lower for word in success_words):
        return "success"
    return "insight"


def _highlight_observation_text(text: str) -> str:
    """Highlight metrics, dates, and column names in observation prose."""
    pattern = re.compile(
        r"(\$[\d,]+\.?\d*|\b\d+\.?\d*%|\b0\.\d+\b|\b\d{4}-\d{2}-\d{2}\b|'[^']+')"
    )
    parts = []
    last = 0
    for match in pattern.finditer(text):
        parts.append(_esc(text[last : match.start()]))
        parts.append(f'<span class="obs-hl">{_esc(match.group())}</span>')
        last = match.end()
    parts.append(_esc(text[last:]))
    return "".join(parts)


def _observation_tone_stats(observations: dict[str, list[str]]) -> dict[str, int]:
    stats = {"insight": 0, "success": 0, "warning": 0, "steps": 0, "total": 0}
    for step_obs in observations.values():
        if not step_obs:
            continue
        stats["steps"] += 1
        for obs in step_obs:
            stats["total"] += 1
            stats[_classify_observation(obs)] += 1
    return stats


def _generate_observation_chart(observations: dict, charts_dir: str) -> str | None:
    """Bar chart of observation tones per analysis step."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    ordered_steps = [
        step
        for step in _OBSERVATION_STEP_ORDER
        if step in observations and observations[step]
    ]
    if not ordered_steps:
        return None

    insight_counts = []
    success_counts = []
    warning_counts = []
    labels = []

    for step in ordered_steps:
        labels.append(_STEP_STYLES.get(step, ("#64748b", step))[1])
        tones = [_classify_observation(o) for o in observations[step]]
        insight_counts.append(tones.count("insight"))
        success_counts.append(tones.count("success"))
        warning_counts.append(tones.count("warning"))

    fig, ax = plt.subplots(figsize=(10, max(3.5, len(labels) * 0.45)))
    y_pos = range(len(labels))
    ax.barh(y_pos, insight_counts, color="#2563eb", label="Insight")
    ax.barh(
        y_pos,
        success_counts,
        left=insight_counts,
        color="#16a34a",
        label="Confirmed",
    )
    left_warn = [i + s for i, s in zip(insight_counts, success_counts)]
    ax.barh(y_pos, warning_counts, left=left_warn, color="#f59e0b", label="Attention")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Observation count")
    ax.set_title("LLM analyst observations by step")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()

    os.makedirs(charts_dir, exist_ok=True)
    path = os.path.join(charts_dir, "observation_insights.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)

    with open(path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("ascii")


def _build_observations_visualization(
    observations: dict[str, list[str]], charts_dir: str
) -> str:
    """Visual timeline of LLM-generated analyst observations."""
    if not observations:
        return "<p class='muted'>No analyst observations (run workflow with an LLM).</p>"

    stats = _observation_tone_stats(observations)
    summary_strip = f"""
    <div class="obs-summary-grid">
      <div class="obs-stat"><span class="obs-stat-val">{stats['steps']}</span><span class="obs-stat-lbl">Analysis steps</span></div>
      <div class="obs-stat"><span class="obs-stat-val">{stats['total']}</span><span class="obs-stat-lbl">LLM observations</span></div>
      <div class="obs-stat obs-stat-insight"><span class="obs-stat-val">{stats['insight']}</span><span class="obs-stat-lbl">Insights</span></div>
      <div class="obs-stat obs-stat-success"><span class="obs-stat-val">{stats['success']}</span><span class="obs-stat-lbl">Confirmed</span></div>
      <div class="obs-stat obs-stat-warning"><span class="obs-stat-val">{stats['warning']}</span><span class="obs-stat-lbl">Needs attention</span></div>
    </div>"""

    chart_b64 = _generate_observation_chart(observations, charts_dir)
    chart_html = ""
    if chart_b64:
        chart_html = f"""
    <div class="obs-chart-wrap">
      <img src="data:image/png;base64,{chart_b64}" alt="Observations by step"/>
    </div>"""

    ordered_steps = list(_OBSERVATION_STEP_ORDER)
    for step in observations:
        if step not in ordered_steps:
            ordered_steps.append(step)

    timeline_steps = []
    step_index = 0
    for step_name in ordered_steps:
        step_obs = observations.get(step_name, [])
        if not step_obs:
            continue
        step_index += 1
        color, short_label = _STEP_STYLES.get(
            step_name, ("#64748b", step_name.replace("_", " ").title())
        )
        title = step_name.replace("_", " ").title()

        cards = []
        for obs in step_obs:
            tone = _classify_observation(obs)
            cards.append(
                f"""
          <div class="obs-card obs-{tone}">
            <span class="obs-tone-badge">{_esc(tone)}</span>
            <p>{_highlight_observation_text(obs)}</p>
          </div>"""
            )

        timeline_steps.append(
            f"""
      <div class="timeline-step">
        <div class="timeline-rail">
          <div class="timeline-dot" style="background:{color}">{step_index}</div>
        </div>
        <div class="timeline-body">
          <div class="timeline-header">
            <h3>{_esc(title)}</h3>
            <span class="step-pill" style="background:{color}">{_esc(short_label)}</span>
          </div>
          <div class="obs-cards">{''.join(cards)}</div>
        </div>
      </div>"""
        )

    return f"""
    {summary_strip}
    {chart_html}
    <div class="obs-timeline">{''.join(timeline_steps)}</div>"""


def build_executive_html(
    results: dict,
    observations: dict[str, list[str]],
    summary: str,
    recommendations: list[str],
    charts_dir: str,
) -> tuple[str, dict[str, str]]:
    """Build HTML executive dashboard and chart file paths."""
    chart_paths = _generate_charts(results, charts_dir)
    visualizations_html = _build_chart_blocks_html(chart_paths, charts_dir, results)
    kpis = _extract_kpis(results)
    revenue_rows = _revenue_by_item_rows(results)
    corr_rows = _correlation_rows(results)
    missing_rows = _missingness_rows(results)

    kpi_cards = "".join(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">{_esc(k['label'])}</div>
          <div class="kpi-value">{_esc(k['value'])}</div>
        </div>"""
        for k in kpis
    )

    observations_html = _build_observations_visualization(observations, charts_dir)

    rec_items = "".join(f"<li>{_esc(rec)}</li>" for rec in recommendations)

    temporal = results.get("detect_temporal_anomalies", {})
    temporal_note = ""
    for col, info in temporal.get("by_column", {}).items():
        if info.get("spike_dates"):
            temporal_note = (
                f"<p><strong>{_esc(col)} spike:</strong> "
                f"{_esc(next(iter(info['spike_dates'].items())))}</p>"
            )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Executive EDA Report</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --text: #0f172a;
      --muted: #64748b;
      --accent: #2563eb;
      --border: #e2e8f0;
    }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      margin: 0;
      padding: 24px;
      line-height: 1.5;
    }}
    .header {{
      background: linear-gradient(135deg, #1e3a8a, #2563eb);
      color: white;
      padding: 28px 32px;
      border-radius: 12px;
      margin-bottom: 24px;
    }}
    .header h1 {{ margin: 0 0 8px; font-size: 1.75rem; }}
    .header p {{ margin: 0; opacity: 0.9; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 16px;
      margin-bottom: 24px;
    }}
    .kpi-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
      box-shadow: 0 1px 2px rgba(0,0,0,0.04);
    }}
    .kpi-label {{ font-size: 0.8rem; color: var(--muted); text-transform: uppercase; }}
    .kpi-value {{ font-size: 1.6rem; font-weight: 700; margin-top: 4px; }}
    .section {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px 24px;
      margin-bottom: 20px;
    }}
    .section h2 {{
      margin: 0 0 16px;
      font-size: 1.15rem;
      border-bottom: 2px solid var(--accent);
      padding-bottom: 8px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.9rem;
    }}
    th, td {{
      border: 1px solid var(--border);
      padding: 10px 12px;
      text-align: left;
    }}
    th {{ background: #f1f5f9; font-weight: 600; }}
    tr:nth-child(even) td {{ background: #fafafa; }}
    .chart-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 16px;
    }}
    .chart-card img {{ max-width: 100%; height: auto; border-radius: 8px; display: block; }}
    .chart-card h3 {{ margin: 0 0 12px; font-size: 1rem; }}
    .css-chart .bar-row {{
      display: grid;
      grid-template-columns: 110px 1fr 72px;
      align-items: center;
      gap: 10px;
      margin-bottom: 10px;
      font-size: 0.85rem;
    }}
    .bar-label {{ color: var(--text); font-weight: 500; }}
    .bar-track {{
      background: #e2e8f0;
      border-radius: 6px;
      height: 22px;
      overflow: hidden;
    }}
    .bar-fill {{
      background: linear-gradient(90deg, #2563eb, #3b82f6);
      height: 100%;
      border-radius: 6px;
      min-width: 2px;
    }}
    .bar-value {{ text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; }}
    .summary-box {{
      background: #eff6ff;
      border-left: 4px solid var(--accent);
      padding: 16px 20px;
      border-radius: 0 8px 8px 0;
    }}
    .muted {{ color: var(--muted); }}
    ul {{ margin: 8px 0; padding-left: 20px; }}
    .obs-summary-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
      gap: 12px;
      margin-bottom: 20px;
    }}
    .obs-stat {{
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      text-align: center;
    }}
    .obs-stat-val {{ display: block; font-size: 1.4rem; font-weight: 700; }}
    .obs-stat-lbl {{ font-size: 0.75rem; color: var(--muted); text-transform: uppercase; }}
    .obs-stat-insight .obs-stat-val {{ color: #2563eb; }}
    .obs-stat-success .obs-stat-val {{ color: #16a34a; }}
    .obs-stat-warning .obs-stat-val {{ color: #d97706; }}
    .obs-chart-wrap {{
      margin-bottom: 24px;
      padding: 12px;
      background: #f8fafc;
      border-radius: 10px;
      border: 1px solid var(--border);
    }}
    .obs-chart-wrap img {{ max-width: 100%; height: auto; display: block; }}
    .obs-timeline {{ display: flex; flex-direction: column; gap: 0; }}
    .timeline-step {{
      display: grid;
      grid-template-columns: 48px 1fr;
      gap: 16px;
      padding-bottom: 20px;
      position: relative;
    }}
    .timeline-step:not(:last-child) .timeline-rail::after {{
      content: "";
      position: absolute;
      left: 23px;
      top: 40px;
      bottom: 0;
      width: 2px;
      background: var(--border);
    }}
    .timeline-dot {{
      width: 36px;
      height: 36px;
      border-radius: 50%;
      color: white;
      font-weight: 700;
      font-size: 0.9rem;
      display: flex;
      align-items: center;
      justify-content: center;
      position: relative;
      z-index: 1;
    }}
    .timeline-header {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 10px;
    }}
    .timeline-header h3 {{ margin: 0; font-size: 1rem; }}
    .step-pill {{
      color: white;
      font-size: 0.7rem;
      font-weight: 600;
      padding: 4px 10px;
      border-radius: 999px;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }}
    .obs-cards {{ display: flex; flex-direction: column; gap: 10px; }}
    .obs-card {{
      border-radius: 8px;
      padding: 12px 14px;
      border-left: 4px solid;
    }}
    .obs-card p {{ margin: 6px 0 0; font-size: 0.92rem; line-height: 1.55; }}
    .obs-insight {{ background: #eff6ff; border-color: #2563eb; }}
    .obs-success {{ background: #f0fdf4; border-color: #16a34a; }}
    .obs-warning {{ background: #fffbeb; border-color: #f59e0b; }}
    .obs-tone-badge {{
      font-size: 0.65rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
    }}
    .obs-hl {{
      background: #fef08a;
      padding: 1px 4px;
      border-radius: 3px;
      font-weight: 600;
    }}
  </style>
</head>
<body>
  <div class="header">
    <h1>Executive Data Summary</h1>
    <p>Automated exploratory analysis · Generated {_esc(datetime.now().strftime("%Y-%m-%d %H:%M"))}</p>
  </div>

  <div class="kpi-grid">{kpi_cards}</div>

  <div class="section">
    <h2>Executive summary</h2>
    <div class="summary-box"><p>{_esc(summary or "No summary available.")}</p></div>
    {temporal_note}
  </div>

  <div class="section">
    <h2>Key visualizations</h2>
    <div class="chart-grid">
      {visualizations_html}
    </div>
  </div>

  <div class="section">
    <h2>Revenue by product</h2>
    {_records_table(revenue_rows, ["Item", "Transactions", "Avg quantity", "Total revenue", "Avg ticket"])}
  </div>

  <div class="section">
    <h2>Data completeness</h2>
    {_records_table(missing_rows, ["Column", "Missing %"])}
  </div>

  <div class="section">
    <h2>Numeric relationships</h2>
    {_records_table(corr_rows, ["Variable A", "Variable B", "Correlation"])}
  </div>

  <div class="section">
    <h2>Strategic recommendations</h2>
    <ul>{rec_items or "<li class='muted'>None</li>"}</ul>
  </div>

  <div class="section">
    <h2>Analyst observations</h2>
    <p class="muted" style="margin-top:0">LLM-generated insights from each workflow step, classified by tone.</p>
    {observations_html}
  </div>
</body>
</html>"""
    return html_doc, chart_paths


def build_plain_text_report(
    results: dict,
    observations: dict[str, list[str]],
    summary: str,
    recommendations: list[str],
) -> str:
    """Original plain-text report format."""
    lines = ["# EDA Workflow Report", ""]
    lines.append("## Analysis Results")
    for step_name, step_results in results.items():
        lines.append(f"\n### {step_name.replace('_', ' ').title()}")
        lines.append(str(step_results))

    lines.append("\n## Observations")
    for step_name, step_obs in observations.items():
        lines.append(f"\n### {step_name.replace('_', ' ').title()}")
        for obs in step_obs:
            lines.append(f"- {obs}")

    lines.append("\n## Summary")
    lines.append(summary or "(none)")

    lines.append("\n## Recommendations")
    for rec in recommendations:
        lines.append(f"- {rec}")

    return "\n".join(lines)

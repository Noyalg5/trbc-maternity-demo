"""Reporting stage: data quality (missingness, distributions) and demographic
balance (target rates by ethnicity / deprivation decile — feeds the equity
story required by design invariant (e)).

No plotting library dependency: histograms are rendered as minimal inline SVG
bars computed from numpy.histogram, and markdown tables are hand-rolled from
DataFrames, keeping this stage dependency-free beyond pandas/numpy.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

COHORT_NUMERIC_COLUMNS = [
    "maternal_age",
    "bmi",
    "parity",
    "gestational_age_weeks",
    "systolic_bp",
    "diastolic_bp",
    "deprivation_decile",
    "booking_delay_weeks",
]


def _svg_histogram(series: pd.Series, bins: int = 12, width: int = 320, height: int = 80) -> str:
    counts, edges = np.histogram(series.dropna(), bins=bins)
    if counts.max() == 0:
        return "<p><em>no data</em></p>"
    bar_width = width / len(counts)
    bars = []
    for i, count in enumerate(counts):
        bar_height = (count / counts.max()) * (height - 10)
        x = i * bar_width
        y = height - bar_height
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width * 0.9:.1f}" '
            f'height="{bar_height:.1f}" fill="#4477aa" />'
        )
    return (
        f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg">'
        f'{"".join(bars)}</svg>'
    )


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    if df.index.name is not None:
        df = df.reset_index()
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    # Avoid df.iterrows(): it builds each row as a Series, which silently
    # upcasts mixed-dtype rows (e.g. an int index alongside float columns)
    # to a common float dtype, turning "1" into "1.0". to_dict("records")
    # reads each column's native dtype directly, so it doesn't.
    for record in df.to_dict(orient="records"):
        lines.append("| " + " | ".join(str(record[h]) for h in df.columns) + " |")
    return "\n".join(lines)


def render_data_quality_html(raw_df: pd.DataFrame, output_path: Path) -> None:
    """Renders missingness + distribution report. Must be called on the
    validated-but-not-yet-cleaned DataFrame, i.e. before clean() imputes away
    the missingness this report exists to surface.
    """
    missing_pct = (raw_df.isna().mean() * 100).round(2).to_frame("missing_%")
    numeric_cols = raw_df.select_dtypes(include="number").columns
    describe = raw_df[numeric_cols].describe().T.round(2)

    histograms = "".join(
        f"<h3>{col}</h3>{_svg_histogram(raw_df[col])}" for col in numeric_cols
    )

    categorical_sections = "".join(
        f"<h3>{col}</h3>"
        f"{(raw_df[col].value_counts(normalize=True) * 100).round(1).to_frame('pct').to_html()}"
        for col in ("ethnicity", "birth_outcome")
        if col in raw_df.columns
    )

    html = f"""<!doctype html>
<html>
<head>
<title>Data Quality Report</title>
<style>
  body {{ font-family: -apple-system, Arial, sans-serif; margin: 2rem; color: #222; }}
  table {{ border-collapse: collapse; margin-bottom: 1.5rem; }}
  th, td {{ border: 1px solid #ccc; padding: 0.3rem 0.6rem; text-align: right; }}
  th {{ background: #f0f0f0; }}
  h1 {{ border-bottom: 2px solid #4477aa; padding-bottom: 0.3rem; }}
</style>
</head>
<body>
<h1>Data Quality Report</h1>
<p>Generated from {len(raw_df)} raw records, pre-imputation.</p>

<h2>Missingness</h2>
{missing_pct.to_html()}

<h2>Numeric Distributions</h2>
{describe.to_html()}
{histograms}

<h2>Categorical Distributions</h2>
{categorical_sections}
</body>
</html>
"""
    output_path.write_text(html)


def render_demographic_balance_md(df: pd.DataFrame, output_path: Path) -> None:
    """Renders birth_outcome rates by ethnicity and deprivation decile —
    feeds the fairness/equity story (design invariant (e)).
    """
    ethnicity_table = (
        pd.crosstab(df["ethnicity"], df["birth_outcome"], normalize="index") * 100
    ).round(1)
    deprivation_table = (
        pd.crosstab(df["deprivation_decile"], df["birth_outcome"], normalize="index") * 100
    ).round(1)

    lines = [
        "# Demographic Balance Report",
        "",
        "Birth outcome rates (%) broken down by protected attributes, feeding "
        "the fairness/equity story (design invariant (e) in PROJECT.md).",
        "",
        "## By Ethnicity",
        "",
        dataframe_to_markdown(ethnicity_table),
        "",
        "## By Deprivation Decile",
        "",
        "IMD decile, 1 = most deprived, 10 = least deprived.",
        "",
        dataframe_to_markdown(deprivation_table),
        "",
    ]
    output_path.write_text("\n".join(lines))


def render_summary_json(df: pd.DataFrame, output_path: Path) -> None:
    """Structured companion to render_data_quality_html /
    render_demographic_balance_md, for downstream consumers (the
    dashboard's Cohort tab) that need machine-readable numbers rather than
    scraping markdown/HTML. Called on the cleaned (imputed) DataFrame — the
    analysis-ready cohort, not the raw pre-imputation snapshot the quality
    report itself uses to surface missingness.
    """
    histograms = {}
    for col in COHORT_NUMERIC_COLUMNS:
        counts, edges = np.histogram(df[col].dropna(), bins=12)
        histograms[col] = {"bin_edges": edges.round(2).tolist(), "counts": counts.tolist()}

    ethnicity_pct = (df["ethnicity"].value_counts(normalize=True) * 100).round(1).to_dict()
    deprivation_pct = {
        str(k): v
        for k, v in (df["deprivation_decile"].value_counts(normalize=True) * 100).round(1).sort_index().items()
    }
    outcome_pct = (df["birth_outcome"].value_counts(normalize=True) * 100).round(1).to_dict()

    outcome_by_ethnicity = (
        (pd.crosstab(df["ethnicity"], df["birth_outcome"], normalize="index") * 100).round(1).to_dict(orient="index")
    )
    outcome_by_deprivation = {
        str(k): v
        for k, v in (
            (pd.crosstab(df["deprivation_decile"], df["birth_outcome"], normalize="index") * 100)
            .round(1)
            .to_dict(orient="index")
        ).items()
    }

    summary = {
        "n_records": len(df),
        "numeric_describe": df[COHORT_NUMERIC_COLUMNS].describe().round(2).to_dict(),
        "numeric_histograms": histograms,
        "ethnicity_distribution_pct": ethnicity_pct,
        "deprivation_distribution_pct": deprivation_pct,
        "outcome_base_rates_pct": outcome_pct,
        "outcome_by_ethnicity_pct": outcome_by_ethnicity,
        "outcome_by_deprivation_decile_pct": outcome_by_deprivation,
    }
    output_path.write_text(json.dumps(summary, indent=2, default=str))

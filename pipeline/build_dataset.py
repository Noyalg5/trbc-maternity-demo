"""Pipeline orchestrator: load -> validate -> clean -> engineer -> split ->
scale -> persist.

Invoked via `make data` (`python -m pipeline.build_dataset`). Every tunable
(record count, seed, missingness rate, split ratios, output paths) comes from
config.yaml, never hardcoded here.
"""

from __future__ import annotations

import joblib

from pipeline.clean import clean
from pipeline.config import REPO_ROOT, load_config
from pipeline.datasource import get_data_source
from pipeline.db_writer import write_raw_records
from pipeline.feature_engineer import apply_scaler, engineer_features, fit_scaler
from pipeline.reports import render_data_quality_html, render_demographic_balance_md, render_summary_json
from pipeline.split import split
from pipeline.validate import validate


def main() -> None:
    config = load_config()
    data_cfg = config["data"]
    pipeline_cfg = config["pipeline"]

    processed_dir = REPO_ROOT / pipeline_cfg["processed_dir"]
    reports_dir = REPO_ROOT / pipeline_cfg["reports_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    source = get_data_source(config)
    raw_df = source.load()

    validated_df = validate(raw_df)
    render_data_quality_html(validated_df, reports_dir / "data_quality.html")

    cleaned_df = clean(validated_df)
    render_demographic_balance_md(cleaned_df, reports_dir / "demographic_balance.md")
    render_summary_json(cleaned_df, reports_dir / "summary.json")

    write_raw_records(cleaned_df, config["db"])

    engineered_df = engineer_features(cleaned_df)

    ratios = pipeline_cfg["splits"]
    train_df, val_df, test_df = split(
        engineered_df,
        ratios=(ratios["train"], ratios["val"], ratios["test"]),
        seed=data_cfg["random_seed"],
    )

    scaler = fit_scaler(train_df)
    train_scaled = apply_scaler(train_df, scaler)
    val_scaled = apply_scaler(val_df, scaler)
    test_scaled = apply_scaler(test_df, scaler)

    train_scaled.to_parquet(processed_dir / "train.parquet", index=False)
    val_scaled.to_parquet(processed_dir / "val.parquet", index=False)
    test_scaled.to_parquet(processed_dir / "test.parquet", index=False)
    joblib.dump(scaler, processed_dir / "scaler.joblib")

    print(
        f"Wrote {len(train_scaled)}/{len(val_scaled)}/{len(test_scaled)} "
        f"train/val/test records to {processed_dir}"
    )
    print(f"Reports written to {reports_dir}")
    print(f"Raw records written to MySQL table 'deliveries'")


if __name__ == "__main__":
    main()

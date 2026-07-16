import pandera.errors
import pytest

from data.generate import generate_synthetic_records
from pipeline.clean import clean
from pipeline.feature_engineer import NUMERIC_FEATURES, engineer_features, fit_scaler
from pipeline.split import split
from pipeline.validate import validate

N_RECORDS = 2000
SEED = 42
MISSINGNESS_RATE = 0.04


@pytest.fixture(scope="module")
def raw_df():
    return generate_synthetic_records(
        n_records=N_RECORDS, random_seed=SEED, missingness_rate=MISSINGNESS_RATE
    )


def test_schema_validates_raw_data(raw_df):
    validated = validate(raw_df)
    assert len(validated) == N_RECORDS


def test_schema_rejects_out_of_range_values(raw_df):
    bad_df = raw_df.copy()
    bad_df.loc[0, "maternal_age"] = 99
    with pytest.raises(pandera.errors.SchemaError):
        validate(bad_df)


def test_split_is_stratified(raw_df):
    validated = validate(raw_df)
    cleaned = clean(validated)
    engineered = engineer_features(cleaned)

    train_df, val_df, test_df = split(
        engineered, ratios=(0.70, 0.15, 0.15), seed=SEED
    )

    assert len(train_df) + len(val_df) + len(test_df) == len(engineered)

    full_rates = engineered["birth_outcome"].value_counts(normalize=True)
    for name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
        part_rates = part["birth_outcome"].value_counts(normalize=True)
        for outcome, full_rate in full_rates.items():
            part_rate = part_rates.get(outcome, 0.0)
            assert abs(part_rate - full_rate) < 0.02, (
                f"{name} split rate for {outcome} ({part_rate:.3f}) diverges "
                f"from overall rate ({full_rate:.3f}) by more than 2%"
            )


def test_no_leakage_scaler_fit_on_train_only(raw_df):
    validated = validate(raw_df)
    cleaned = clean(validated)
    engineered = engineer_features(cleaned)

    train_df, val_df, test_df = split(
        engineered, ratios=(0.70, 0.15, 0.15), seed=SEED
    )

    scaler = fit_scaler(train_df)

    # The scaler's fitted mean must match the train split alone, not the
    # full dataset (which would indicate val/test leaked into fitting).
    train_means = train_df[NUMERIC_FEATURES].mean().to_numpy()
    full_means = engineered[NUMERIC_FEATURES].mean().to_numpy()

    assert scaler.mean_ == pytest.approx(train_means, abs=1e-8)
    assert not (scaler.mean_ == pytest.approx(full_means, abs=1e-8))

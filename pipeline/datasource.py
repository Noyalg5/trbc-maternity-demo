"""Swappable DataSource interface — design invariant (a) in PROJECT.md.

Pipeline, model, and service code must depend only on `DataSource.load()`,
never on a concrete backend. Backend selection is a config value
(`data.source` in config.yaml: synthetic | mysql | nhs_fhir), never a code
change to callers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class DataSource(ABC):
    """Returns a DataFrame of raw maternity records, one row per delivery,
    with the column contract defined in pipeline/schema.py::RawDeliverySchema.
    """

    @abstractmethod
    def load(self) -> pd.DataFrame:
        raise NotImplementedError


class SyntheticSource(DataSource):
    """Demo backend: generates synthetic records in-process (data/generate.py).

    This is the "ground truth" stand-in for production. It is what makes the
    KTP proof of concept runnable without real TRBC data or NHS access.
    """

    def __init__(self, n_records: int, random_seed: int, missingness_rate: float):
        self.n_records = n_records
        self.random_seed = random_seed
        self.missingness_rate = missingness_rate

    def load(self) -> pd.DataFrame:
        from data.generate import generate_synthetic_records

        return generate_synthetic_records(
            n_records=self.n_records,
            random_seed=self.random_seed,
            missingness_rate=self.missingness_rate,
        )


class MySQLSource(DataSource):
    """Production backend: TRBC's historical MySQL `deliveries` table.

    Production swap: implement `.load()` to run a `SELECT` against the
    `deliveries` table (see infra/mysql/init/001_schema.sql for the schema)
    over the connection details in config.yaml's `db` section, paginating/
    chunking across the full 7+ year history, and return a DataFrame matching
    the same column contract as SyntheticSource
    (pipeline/schema.py::RawDeliverySchema). Set `data.source: mysql` in
    config.yaml to activate it — no pipeline/model/service code changes
    required.
    """

    def load(self) -> pd.DataFrame:
        raise NotImplementedError(
            "MySQLSource is a production stub. Implement .load() to query "
            "the `deliveries` table over the full historical dataset when "
            "wiring up real TRBC MySQL data."
        )


class NHSFHIRSource(DataSource):
    """Production backend: NHS FHIR-compliant maternity data API.

    Production swap: implement `.load()` to authenticate against the NHS
    FHIR endpoint, page through Patient/Encounter/Observation resources for
    maternity episodes, map them onto the same column contract as
    SyntheticSource (pipeline/schema.py::RawDeliverySchema), and return the
    resulting DataFrame. Set `data.source: nhs_fhir` in config.yaml to
    activate it — no pipeline/model/service code changes required.
    """

    def load(self) -> pd.DataFrame:
        raise NotImplementedError(
            "NHSFHIRSource is a production stub. Implement .load() to pull "
            "and map records from the NHS FHIR API when integrating real "
            "NHS maternity data."
        )


def get_data_source(config: dict) -> DataSource:
    source = config["data"]["source"]
    if source == "synthetic":
        return SyntheticSource(
            n_records=config["data"]["n_records"],
            random_seed=config["data"]["random_seed"],
            missingness_rate=config["data"]["missingness_rate"],
        )
    if source == "mysql":
        return MySQLSource()
    if source == "nhs_fhir":
        return NHSFHIRSource()
    raise ValueError(f"Unknown data.source: {source!r}")

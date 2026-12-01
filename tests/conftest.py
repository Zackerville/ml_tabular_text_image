"""Shared pytest fixtures: import path, headless matplotlib, isolated output folders."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from modules import config, tabular  # noqa: E402


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False,
                     help="also run tests that download pretrained models")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: needs network access / pretrained weights")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="needs --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def isolated_dirs(tmp_path, monkeypatch):
    """Redirect every output folder to a temp dir so tests never touch real artefacts."""
    for name in ("FEATURES_DIR", "RESULTS_DIR", "FIG_DIR", "SPLITS_DIR", "CACHE_DIR"):
        d = tmp_path / name.lower()
        d.mkdir()
        monkeypatch.setattr(config, name, d)
    yield tmp_path


def make_hotel(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Synthetic table with the same 32 columns, missing values and quirks as the real data."""
    rng = np.random.default_rng(seed)
    months = list(tabular.MONTHS)
    lead = rng.gamma(1.5, 60, n).round()
    deposit = rng.choice(["No Deposit", "Non Refund", "Refundable"], n, p=[0.85, 0.13, 0.02])
    logit = -1.2 + 0.006 * lead + 2.5 * (deposit == "Non Refund") + rng.normal(0, 1, n)
    canceled = (logit > 0).astype(int)
    df = pd.DataFrame({
        "hotel": rng.choice(["City Hotel", "Resort Hotel"], n),
        "is_canceled": canceled,
        "lead_time": lead.astype(int),
        "arrival_date_year": rng.choice([2015, 2016, 2017], n),
        "arrival_date_month": rng.choice(months, n),
        "arrival_date_week_number": rng.integers(1, 54, n),
        "arrival_date_day_of_month": rng.integers(1, 29, n),
        "stays_in_weekend_nights": rng.integers(0, 3, n),
        "stays_in_week_nights": rng.integers(0, 6, n),
        "adults": rng.choice([1, 2, 3], n, p=[0.2, 0.7, 0.1]),
        "children": rng.choice([0.0, 1.0, 2.0], n, p=[0.9, 0.07, 0.03]),
        "babies": rng.choice([0, 1], n, p=[0.98, 0.02]),
        "meal": rng.choice(["BB", "HB", "SC", "Undefined", "FB"], n),
        "country": rng.choice(["PRT", "GBR", "FRA", "ESP", "DEU"] + [f"C{i:02d}" for i in range(40)], n),
        "market_segment": rng.choice(["Online TA", "Offline TA/TO", "Direct", "Corporate"], n),
        "distribution_channel": rng.choice(["TA/TO", "Direct", "Corporate"], n),
        "is_repeated_guest": rng.choice([0, 1], n, p=[0.95, 0.05]),
        "previous_cancellations": rng.choice([0, 1, 2], n, p=[0.9, 0.08, 0.02]),
        "previous_bookings_not_canceled": rng.choice([0, 1, 5], n, p=[0.9, 0.07, 0.03]),
        "reserved_room_type": rng.choice(list("ADEFG"), n),
        "assigned_room_type": rng.choice(list("ADEFG"), n),
        "booking_changes": rng.choice([0, 1, 2], n, p=[0.85, 0.1, 0.05]),
        "deposit_type": deposit,
        "agent": rng.choice([9.0, 240.0, 1.0, 14.0] + [float(i) for i in range(300, 340)], n),
        "company": rng.choice([40.0, 223.0, 67.0], n),
        "days_in_waiting_list": rng.choice([0, 10, 50], n, p=[0.95, 0.03, 0.02]),
        "customer_type": rng.choice(["Transient", "Transient-Party", "Contract", "Group"], n),
        "adr": rng.gamma(4, 25, n).round(2),
        "required_car_parking_spaces": rng.choice([0, 1], n, p=[0.92, 0.08]),
        "total_of_special_requests": rng.integers(0, 4, n),
        "reservation_status": np.where(canceled == 1, "Canceled", "Check-Out"),
        "reservation_status_date": "2016-01-01",
    })
    # missing values like the real table
    df.loc[rng.random(n) < 0.94, "company"] = np.nan
    df.loc[rng.random(n) < 0.14, "agent"] = np.nan
    df.loc[rng.random(n) < 0.01, "country"] = np.nan
    df.loc[df.index[:4], "children"] = np.nan
    # invalid rows + exact duplicates
    df.loc[df.index[5], "adr"] = -6.38
    df.loc[df.index[6], "adr"] = 5400.0
    df.loc[df.index[7], ["adults", "children", "babies"]] = [0, 0.0, 0]
    return pd.concat([df, df.iloc[20:120]], ignore_index=True)


@pytest.fixture(scope="session")
def hotel_df():
    return make_hotel()

"""Hotel Booking Demand (Resort Hotel): download, cleaning, column roles, fixed split.

Source: Antonio, Almeida & Nunes (2019), "Hotel booking demand datasets",
Data in Brief 22, 41-49. The CSV is fetched from the TidyTuesday mirror.

Everything in ``clean_hotels`` is a fixed rule decided in advance: nothing is
*estimated* from the data, so running it before the split does not carry
information from one partition into another. (The duplicate rule compares
complete records, outcome columns included, so it is not label-free in the
literal sense; see the note in ``clean_hotels``.) Anything that is learned
(imputation values, scaling, category vocabularies) lives in
``src/preprocessing.py`` inside a Pipeline.
"""

from __future__ import annotations

import hashlib
import urllib.request

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_PROCESSED, DATA_RAW, SCHEME, SEED

HOTELS_URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
    "master/data/2020/2020-02-11/hotels.csv"
)
HOTELS_SHA256 = "7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06"
HOTELS_PATH = DATA_RAW / "hotels.csv"
SPLIT_PATH = DATA_PROCESSED / "hotel_split.csv"

TARGET = "is_canceled"

# ---------------------------------------------------------------- column roles
# Prediction moment assumed throughout the study: the time the booking is made.

# Written when the booking is closed; they encode the outcome itself.
TARGET_DERIVED = ["reservation_status", "reservation_status_date"]

# Updated after the booking is made (up to check-in or cancellation), so their
# final value is not available at prediction time. See the evidence table in
# notebooks/01_data_preparation.ipynb.
POST_BOOKING = ["assigned_room_type", "booking_changes", "required_car_parking_spaces"]

# The article that publishes the data warns that "it is also common for hotels
# not to know the correct nationality of the customer until the moment of
# check-in": for a booking that is cancelled the field keeps whatever was
# entered at booking, for a guest who arrives it is corrected. Its value
# therefore depends on the outcome and is excluded.
UPDATED_AT_CHECK_IN = ["country"]

# Named in the same warning (customers change the number of persons, the length
# of stay or the meal plan at check-in or during the stay). The booking-time
# value exists for these, so they are kept as features, and the effect of
# removing them is measured in notebook 01 (table q1_cautioned_ablation).
CAUTIONED = ["adults", "children", "stays_in_weekend_nights", "stays_in_week_nights", "meal"]

# Kept in the frame for analysis (drift checks, error analysis) but not used as
# a feature: a deployed model scores bookings from years it has never seen.
METADATA = ["arrival_date_year"]

NUMERIC = [
    "lead_time",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "days_in_waiting_list",
    "adr",
    "total_of_special_requests",
]

CATEGORICAL = [
    "arrival_date_month",
    "meal",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
    "agent",  # travel-agency ID: a code, not a quantity
    "company",  # company ID: a code, not a quantity
]

FEATURES = NUMERIC + CATEGORICAL

SPLIT_FRACTIONS = {"train": 0.60, "val": 0.20, "test": 0.20}


# ------------------------------------------------------------------- loading
def download_hotels() -> None:
    """Download the raw CSV once and verify its checksum."""
    if not HOTELS_PATH.exists():
        HOTELS_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HOTELS_URL, HOTELS_PATH)
    digest = hashlib.sha256(HOTELS_PATH.read_bytes()).hexdigest()
    if digest != HOTELS_SHA256:
        raise RuntimeError(f"Unexpected checksum for {HOTELS_PATH}: {digest}")


def load_hotels_raw() -> pd.DataFrame:
    """All 119,390 bookings (both hotels), exactly as published."""
    download_hotels()
    df = pd.read_csv(HOTELS_PATH)
    df.index.name = "row_id"
    return df


def _id_to_category(col: pd.Series) -> pd.Series:
    """Turn a float ID column (e.g. 240.0) into string codes, keeping NaN."""
    out = col.astype("Int64").astype("string").astype(object)
    return out.where(col.notna(), np.nan)


def clean_hotels(
    raw: pd.DataFrame, drop_duplicates: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the fixed cleaning rules; return the clean frame and a step log.

    ``drop_duplicates=False`` exists only for the duplicate-leakage check in
    notebook 01; every other experiment uses the default.
    """
    steps = []

    def log(step: str, df: pd.DataFrame) -> None:
        steps.append({"step": step, "rows": len(df), "cancel_rate": df[TARGET].mean()})

    log("raw (both hotels)", raw)

    df = raw[raw["hotel"] == "Resort Hotel"].drop(columns="hotel")
    log("keep Resort Hotel only", df)

    # Exact duplicates: with no booking ID we cannot tell repeated records from
    # distinct identical bookings, and identical rows on both sides of a split
    # would let a model be scored on rows it has memorised. The comparison uses
    # the complete record (all published columns, outcome included), so two
    # bookings with the same features but different outcomes are both kept.
    if drop_duplicates:
        df = df.drop_duplicates()
        log("drop exact duplicate rows", df)

    guests = df["adults"] + df["children"].fillna(0) + df["babies"]
    df = df[guests > 0]
    log("drop bookings with zero guests", df)

    df = df[df["adr"] >= 0]
    log("drop negative average daily rate", df)

    df = df.copy()
    for col in ("agent", "company"):
        df[col] = _id_to_category(df[col])
    for col in df.select_dtypes(exclude="number").columns:
        df[col] = df[col].astype(object)

    return df, pd.DataFrame(steps)


def load_hotel_clean() -> pd.DataFrame:
    return clean_hotels(load_hotels_raw())[0]


# --------------------------------------------------------------------- split
def make_partitions(
    y: pd.Series, seed: int = SEED, stratify: bool = True
) -> pd.Series:
    """Assign each row to train / val / test (60 / 20 / 20)."""
    idx = y.index.to_numpy()
    test_frac = SPLIT_FRACTIONS["test"]
    val_frac_of_dev = SPLIT_FRACTIONS["val"] / (1 - test_frac)

    dev_idx, test_idx = train_test_split(
        idx, test_size=test_frac, random_state=seed, stratify=y if stratify else None
    )
    train_idx, val_idx = train_test_split(
        dev_idx,
        test_size=val_frac_of_dev,
        random_state=seed,
        stratify=y.loc[dev_idx] if stratify else None,
    )
    part = pd.Series(index=y.index, dtype=object, name="partition")
    part.loc[train_idx] = "train"
    part.loc[val_idx] = "val"
    part.loc[test_idx] = "test"
    return part


def save_partitions(part: pd.Series) -> None:
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    part.to_csv(SPLIT_PATH)


_MONTHS = {
    name: number
    for number, name in enumerate(
        ["January", "February", "March", "April", "May", "June", "July",
         "August", "September", "October", "November", "December"],
        start=1,
    )
}


def arrival_date(df: pd.DataFrame) -> pd.Series:
    """Arrival date assembled from the three arrival_date_* columns."""
    return pd.to_datetime(
        {
            "year": df["arrival_date_year"],
            "month": df["arrival_date_month"].map(_MONTHS),
            "day": df["arrival_date_day_of_month"],
        }
    )


def temporal_partitions(df: pd.DataFrame, part: pd.Series) -> pd.Series:
    """Re-split the development rows (train + val of the fixed split) by time.

    The earliest 75% of development rows by arrival date become "train", the
    latest 25% become "val" (the same sizes as the stratified split). Test rows
    keep the label "test" and are never used under this scheme.
    """
    dev = df[part != "test"]
    order = arrival_date(dev).sort_values(kind="stable").index
    cut = int(len(order) * 0.75)
    out = part.copy()
    out.loc[order[:cut]] = "train"
    out.loc[order[cut:]] = "val"
    return out


def load_partitions(
    include_test: bool = False, scheme: str | None = None
) -> dict[str, pd.DataFrame]:
    """Return the fixed partitions created in notebook 01.

    The test partition is only returned when explicitly requested; it must be
    used exactly once, in the final evaluation of Question 5.

    ``scheme`` defaults to ``src.config.SCHEME`` ("stratified" unless the
    environment variable CENG463_SPLIT_SCHEME says otherwise).
    """
    scheme = SCHEME if scheme is None else scheme
    if not SPLIT_PATH.exists():
        raise FileNotFoundError("Run notebooks/01_data_preparation.ipynb first.")
    df = load_hotel_clean()
    part = pd.read_csv(SPLIT_PATH, index_col="row_id")["partition"]
    if not part.index.equals(df.index):
        raise RuntimeError("Saved split does not match the cleaned data.")
    if scheme == "temporal":
        if include_test:
            raise RuntimeError("The test partition belongs to the stratified scheme only.")
        part = temporal_partitions(df, part)
    elif scheme != "stratified":
        raise ValueError(f"Unknown split scheme: {scheme!r}")
    names = ["train", "val"] + (["test"] if include_test else [])
    return {name: df[part == name] for name in names}


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[FEATURES], df[TARGET]

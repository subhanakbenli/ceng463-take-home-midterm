"""Communities and Crime (UCI dataset 183): download, column roles, fixed split.

Source: M. Redmond (2009), "Communities and Crime", UCI Machine Learning
Repository. 1,994 US communities described by 1990 Census and 1990 LEMAS
variables; the response is the 1995 FBI UCR violent-crime rate per capita.

Every numeric column (features and target) is published already normalised to
the range 0.00-1.00 by the donor (equal-interval binning; values more than
3 SD from the mean are clipped to 0.00 / 1.00). Nothing in this module is
estimated from the data: learned steps (dropping sparse columns, imputation,
scaling) live in ``src/models_reg.py`` inside a Pipeline.
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_PROCESSED, DATA_RAW, SEED

CRIME_URL = "https://archive.ics.uci.edu/static/public/183/communities+and+crime.zip"
CRIME_SHA256 = "f0dcda420cdecc4dcf58939f6e6e637969d14ac8f95da1abde495088714c5038"
CRIME_PATH = DATA_RAW / "communities_and_crime.zip"
CRIME_SPLIT_PATH = DATA_PROCESSED / "crime_split.csv"

TARGET = "ViolentCrimesPerPop"

# ---------------------------------------------------------------- column roles
# Declared "not predictive" in communities.names: identifiers and the donor's
# own fold number. They stay in the frame for analysis (residuals by state,
# naming communities) but are never passed to a model.
NON_PREDICTIVE = ["state", "county", "community", "communityname", "fold"]

SPLIT_FRACTIONS = {"train": 0.60, "val": 0.20, "test": 0.20}
N_STRATA = 5  # target quantile bins used to stratify the split


# ------------------------------------------------------------------- loading
def download_crime() -> None:
    """Download the UCI archive once and verify its checksum."""
    if not CRIME_PATH.exists():
        CRIME_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(CRIME_URL, CRIME_PATH)
    digest = hashlib.sha256(CRIME_PATH.read_bytes()).hexdigest()
    if digest != CRIME_SHA256:
        raise RuntimeError(f"Unexpected checksum for {CRIME_PATH}: {digest}")


def read_names_file() -> str:
    """The dataset description (communities.names) as text."""
    download_crime()
    with zipfile.ZipFile(CRIME_PATH) as archive:
        return archive.read("communities.names").decode("latin-1")


def load_crime() -> pd.DataFrame:
    """All 1,994 communities, exactly as published ("?" read as missing)."""
    names = [
        line.split()[1]
        for line in read_names_file().splitlines()
        if line.startswith("@attribute")
    ]
    with zipfile.ZipFile(CRIME_PATH) as archive:
        df = pd.read_csv(
            io.BytesIO(archive.read("communities.data")),
            header=None,
            names=names,
            na_values="?",
        )
    df["communityname"] = df["communityname"].astype(object)
    df.index.name = "row_id"
    return df


def feature_names(df: pd.DataFrame) -> list[str]:
    """The 122 predictive columns, in file order."""
    return [c for c in df.columns if c not in NON_PREDICTIVE and c != TARGET]


# --------------------------------------------------------------------- split
def target_strata(y: pd.Series, n_bins: int = N_STRATA) -> pd.Series:
    """Quantile bin of the target, used only to stratify the split."""
    return pd.qcut(y, q=n_bins, labels=False, duplicates="drop")


def make_crime_partitions(
    y: pd.Series, seed: int = SEED, stratify: bool = True
) -> pd.Series:
    """Assign each row to train / val / test (60 / 20 / 20).

    With ``stratify=True`` the split is stratified on target quantile bins so
    the skewed response has the same distribution in the three partitions.
    """
    idx = y.index.to_numpy()
    strata = target_strata(y) if stratify else None
    test_frac = SPLIT_FRACTIONS["test"]
    val_frac_of_dev = SPLIT_FRACTIONS["val"] / (1 - test_frac)

    dev_idx, test_idx = train_test_split(
        idx, test_size=test_frac, random_state=seed, stratify=strata
    )
    train_idx, val_idx = train_test_split(
        dev_idx,
        test_size=val_frac_of_dev,
        random_state=seed,
        stratify=strata.loc[dev_idx] if stratify else None,
    )
    part = pd.Series(index=y.index, dtype=object, name="partition")
    part.loc[train_idx] = "train"
    part.loc[val_idx] = "val"
    part.loc[test_idx] = "test"
    return part


def save_crime_partitions(part: pd.Series) -> None:
    CRIME_SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    part.to_csv(CRIME_SPLIT_PATH)


def load_crime_partitions(include_test: bool = False) -> dict[str, pd.DataFrame]:
    """Return the fixed partitions created in notebook 03.

    The test partition is only returned when explicitly requested. Only
    notebook 03b (``03b_regression_test_check``) requests it, after notebook 03
    has frozen every choice in ``tables/q3_final_configs.json``.
    """
    if not CRIME_SPLIT_PATH.exists():
        raise FileNotFoundError("Run notebooks/03_regression.ipynb first.")
    df = load_crime()
    part = pd.read_csv(CRIME_SPLIT_PATH, index_col="row_id")["partition"]
    if not part.index.equals(df.index):
        raise RuntimeError("Saved split does not match the data.")
    names = ["train", "val"] + (["test"] if include_test else [])
    return {name: df[part == name] for name in names}


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[feature_names(df)], df[TARGET]


__all__ = [
    "CRIME_SPLIT_PATH",
    "NON_PREDICTIVE",
    "TARGET",
    "feature_names",
    "load_crime",
    "load_crime_partitions",
    "make_crime_partitions",
    "read_names_file",
    "save_crime_partitions",
    "split_xy",
    "target_strata",
]

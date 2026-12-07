import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


DATA_URL = "https://economics.mit.edu/sites/default/files/publications/jtpa.raw"
COLUMNS = [
    "id", "earnings", "assignment", "training", "male", "hsorged",
    "black", "hispanic", "married", "wkless13", "afdc", "age2225",
    "age2629", "age3035", "age3644", "age4554", "class_tr", "ojt_jsa",
    "f2sms",
]
PRE_ASSIGNMENT = COLUMNS[4:-1]
ASSIGNMENT_PROBABILITY = 2 / 3
DEFAULT_SEED = 42


@dataclass(frozen=True)
class DataSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    sha256: str


def load_data(data_dir: Path, seed: int = DEFAULT_SEED) -> DataSplit:
    """Load the original file and split 60/20/20, stratifying by assignment."""
    data_dir = Path(data_dir)
    path = data_dir / "jtpa.raw"
    if path.exists():
        payload = path.read_bytes()
    else:
        with urlopen(DATA_URL, timeout=60) as response:
            payload = response.read()

    data = pd.read_csv(io.BytesIO(payload), sep=r"\s+", header=None)
    if data.shape != (11_204, len(COLUMNS)):
        raise ValueError(f"Unexpected MIT file dimensions: {data.shape}")
    data.columns = COLUMNS
    if data.isna().any().any() or not np.isfinite(data.to_numpy()).all():
        raise ValueError("Unexpected missing or non-finite value in the MIT file.")
    if not data["id"].is_unique or (data["earnings"] < 0).any():
        raise ValueError("Unexpected duplicate ID or negative earnings in the MIT file.")
    counts = data.groupby(["male", "assignment"]).size().to_dict()
    expected = {(0, 0): 2014, (0, 1): 4088, (1, 0): 1703, (1, 1): 3399}
    if counts != expected:
        raise ValueError(f"Unexpected counts by sex and assignment: {counts}")
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)

    train, holdout = train_test_split(
        data, test_size=0.4, random_state=seed, stratify=data["assignment"],
    )
    validation, test = train_test_split(
        holdout, test_size=0.5, random_state=seed, stratify=holdout["assignment"],
    )
    return DataSplit(
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
        hashlib.sha256(payload).hexdigest(),
    )


def make_features(frame: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Construct only baseline features. Preserve fractional published imputations."""
    features = frame[PRE_ASSIGNMENT].copy()
    if mode == "engineered":
        age_indicators = ["age2225", "age2629", "age3035", "age3644", "age4554"]
        features["age_group"] = np.where(
            features[age_indicators].any(axis=1),
            features[age_indicators].to_numpy().argmax(axis=1),
            len(age_indicators),
        )
        features["hs_by_low_employment"] = features["hsorged"] * features["wkless13"]
        features["age_by_hs"] = features["age_group"] * features["hsorged"]
        features["age_by_low_employment"] = features["age_group"] * features["wkless13"]
        features["class_by_low_employment"] = features["class_tr"] * features["wkless13"]
        features["ojt_by_low_employment"] = features["ojt_jsa"] * features["wkless13"]
    elif mode != "baseline":
        raise ValueError(f"Unknown feature mode: {mode}")
    return features

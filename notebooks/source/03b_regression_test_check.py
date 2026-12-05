# %% [markdown]
# # Question 3 – Test-partition check of the frozen regression models
#
# This notebook is run **once, by hand**, after `03_regression.ipynb`; it is not part of
# `tools/run_all.sh`. It reads the frozen configurations written by notebook 03
# (`tables/q3_final_configs.json`: hyperparameters chosen by 5-fold CV on the training
# partition, selected model chosen by lowest CV RMSE), refits every model on the training
# partition exactly as notebook 03 does, and scores it on the test partition. No decision
# depends on these numbers.
#
# The notebook refuses to run if `tables/q3_test_check_run.json` already exists (written at
# the end of the first successful run). Errors are in units of the normalised 0–1
# violent-crime rate.

# %%
import sys

sys.path.insert(0, "..")

import datetime as dt
import hashlib
import warnings

import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from src.config import SEED, TABLES, load_json, save_json, save_table, set_seed
from src.data_reg import load_crime_partitions, split_xy
from src.models_reg import build_reg, regression_metrics

RUN_RECORD = TABLES / "q3_test_check_run.json"
if RUN_RECORD.exists():
    raise RuntimeError(
        f"{RUN_RECORD.name} exists: the test check has already been run "
        f"({RUN_RECORD.read_text().strip()}). Delete that file only if you mean to repeat it."
    )

warnings.filterwarnings("ignore", category=FutureWarning)
set_seed()
pd.set_option("display.width", 200, "display.float_format", "{:.4f}".format)

# %% [markdown]
# ## Frozen configurations (from notebook 03)

# %%
config_path = TABLES / "q3_final_configs.json"
frozen = load_json("q3_final_configs")
assert frozen["seed"] == SEED
assert all("test" not in m for m in frozen["models"].values()), "configs must come from CV/validation only"
MODEL_ORDER = frozen["model_order"]
NAMES = frozen["display_names"]
SELECTED = frozen["selected_model"]
MISSING = frozen["missing_data_strategy"]

pd.DataFrame(
    {
        NAMES[n]: {
            "params": frozen["models"][n]["params"],
            "cv_rmse_mean": frozen["models"][n]["cv"]["cv_rmse_mean"],
            "val_rmse": frozen["models"][n]["val"]["rmse"],
            "selected": n == SELECTED,
        }
        for n in MODEL_ORDER
    }
).T

# %% [markdown]
# ## Refit on the training partition and score on the test partition

# %%
parts = load_crime_partitions(include_test=True)
X_train, y_train = split_xy(parts["train"])
X_test, y_test = split_xy(parts["test"])
assert {k: len(v) for k, v in parts.items()} == frozen["partition_rows"]

rows = {}
with warnings.catch_warnings():
    warnings.simplefilter("ignore", ConvergenceWarning)
    for name in MODEL_ORDER:
        model = build_reg(name, missing=MISSING, **frozen["models"][name]["params"]).fit(X_train, y_train)
        rows[NAMES[name]] = {f"test_{k}": v for k, v in regression_metrics(y_test, model.predict(X_test)).items()}

test_check = pd.DataFrame(rows).T
test_check.insert(0, "val_rmse", [frozen["models"][n]["val"]["rmse"] for n in MODEL_ORDER])
test_check.insert(0, "cv_rmse_mean", [frozen["models"][n]["cv"]["cv_rmse_mean"] for n in MODEL_ORDER])
test_check["selected"] = test_check.index == NAMES[SELECTED]
test_check.index.name = "model"
save_table(test_check, "q3_test_check")
test_check

# %% [markdown]
# ## Run record

# %%
record = {
    "run_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
    "seed": SEED,
    "q3_final_configs_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
    "test_rows": len(y_test),
    "selected_model": SELECTED,
}
save_json(record, "q3_test_check_run")
record

"""Train a random forest on the digits in data/, as config.yaml says. Knows nothing of ledger."""

import json
import os
from pathlib import Path

import joblib
import numpy as np
import yaml
from sklearn.ensemble import RandomForestClassifier

config = yaml.safe_load(Path("config.yaml").read_text())
depth = int(os.environ.get("MAX_DEPTH", config["model"]["max_depth"]))
train, test = (np.loadtxt(f"data/{n}.csv", delimiter=",", dtype=int) for n in ("train", "test"))
model = RandomForestClassifier(
    n_estimators=config["model"]["n_estimators"], max_depth=depth, random_state=config["seed"]
).fit(train[:, :-1], train[:, -1])
accuracy = model.score(test[:, :-1], test[:, -1])
Path("model").mkdir(exist_ok=True)
joblib.dump(model, "model/forest.joblib")
Path("model/metrics.json").write_text(json.dumps({"accuracy": round(accuracy, 4)}))
print(f"test accuracy {accuracy:.3f}")

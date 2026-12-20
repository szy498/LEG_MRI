"""Apply the released XGBoost fold ensembles to new feature rows."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "weights/manifest.json").read_text(encoding="utf-8"))
    features = pd.read_csv(args.input)
    results = features[["Patient_ID"]].copy() if "Patient_ID" in features else pd.DataFrame(index=features.index)
    for strategy in ("QRC", "Fixed_two_C"):
        predictions = []
        for entry in manifest:
            if entry["model"] != strategy:
                continue
            bundle = joblib.load(root / entry["file"])
            values = features[bundle["features"]].to_numpy(dtype=float)
            transformed = bundle["imputer"].transform(values)
            predictions.append(bundle["model"].predict_proba(transformed)[:, 1])
        results[f"{strategy}_probability"] = np.mean(predictions, axis=0)
    results.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()

"""Estimate a price from the command line.

    python predict.py --preset Family
    python predict.py --json '{"GrLivArea": 2200, "OverallQual": 8, ...}'

Missing fields fall back to the dataset medians / modes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.inference import load_bundle, predict_price

ROOT = Path(__file__).resolve().parent


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Estimate an Ames house price")
    p.add_argument("--preset", choices=["Starter", "Family", "Luxury"], default=None)
    p.add_argument("--json", type=str, default=None, help="JSON object with feature values")
    p.add_argument("--file", type=str, default=None, help="JSON file with feature values")
    p.add_argument("--model", type=str, default=str(ROOT / "models" / "model.joblib"))
    p.add_argument("--metadata", type=str, default=str(ROOT / "models" / "metadata.json"))
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    metadata = json.loads(Path(args.metadata).read_text())
    defaults = {name: spec["default"] for name, spec in metadata["fields"].items()}

    values = dict(defaults)
    if args.preset:
        values.update(metadata["presets"][args.preset])
    if args.json:
        values.update(json.loads(args.json))
    if args.file:
        values.update(json.loads(Path(args.file).read_text()))

    bundle = load_bundle(args.model)
    result = predict_price(bundle, values)

    print(f"\nEstimated sale price   ${result['price']:,.0f}")
    print(f"Typical range (80%)    ${result['low']:,.0f} – ${result['high']:,.0f}")
    if result["price_per_sqft"]:
        print(f"Price per sq ft        ${result['price_per_sqft']:,.1f}")
    print()
    return result


if __name__ == "__main__":
    main()

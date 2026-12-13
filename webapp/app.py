"""Flask web app: house price estimator dashboard.

    python webapp/app.py      ->  http://127.0.0.1:5001
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference import load_bundle, predict_price  # noqa: E402

app = Flask(__name__, static_folder="static", template_folder="templates")
app.json.sort_keys = False

BUNDLE_PATH = ROOT / "models" / "model.joblib"
META_PATH = ROOT / "models" / "metadata.json"

_bundle = None
_meta = None


def get_model():
    """Load the model + metadata once."""
    global _bundle, _meta
    if _bundle is None:
        if not BUNDLE_PATH.exists() or not META_PATH.exists():
            raise FileNotFoundError(
                "Model not found. Run `python main.py` in the project root first."
            )
        _bundle = load_bundle(BUNDLE_PATH)
        _meta = json.loads(META_PATH.read_text())
    return _bundle, _meta


def validate(payload: dict, bundle: dict, meta: dict) -> dict:
    """Coerce and clamp form values; reject unknown categories."""
    numeric = set(bundle["features"]["numeric"])
    values: dict = {}

    for name, spec in meta["fields"].items():
        raw = payload.get(name, spec["default"])

        if name in numeric:
            try:
                value = float(raw)
            except (TypeError, ValueError):
                raise ValueError(f"{spec['label']} must be a number.")
            if not math.isfinite(value):
                raise ValueError(f"{spec['label']} must be a number.")
            if "min" in spec:
                value = max(value, spec["min"])
            if "max" in spec:
                value = min(value, spec["max"])
            values[name] = value
        else:
            value = str(raw)
            allowed = {str(option["value"]) for option in spec["options"]}
            if value not in allowed:
                raise ValueError(f"Unknown value for {spec['label']}.")
            values[name] = value

    return values


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/meta")
def api_meta():
    try:
        bundle, meta = get_model()
    except FileNotFoundError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503

    payload = dict(meta)
    payload["ok"] = True
    payload["numeric"] = bundle["features"]["numeric"]
    return jsonify(payload)


@app.post("/api/predict")
def api_predict():
    try:
        bundle, meta = get_model()
    except FileNotFoundError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Send a JSON object."}), 400

    try:
        values = validate(payload, bundle, meta)
        result = predict_price(bundle, values)
    except (ValueError, KeyError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    return jsonify({"ok": True, **result})


@app.get("/api/health")
def api_health():
    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False)

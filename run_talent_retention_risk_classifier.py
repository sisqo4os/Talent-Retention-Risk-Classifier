#!/usr/bin/env python3
# =========================================================
# Model  213: Talent Retention Risk Classifier
# Domain : Education & HR
# File   : talent_retention_risk_classifier.onnx
# Output : retention_risk_score
# =========================================================
# Predicts whether a high-performing employee is at risk of leaving the organisation.
#
# Input features (shape [1, 5]):
#   [0] job_satisfaction_inv           — 1 - satisfaction_score
#   [1] compensation_gap               — Market compensation gap 0–1
#   [2] career_growth_inv              — 1 - growth_opportunity_score
#   [3] manager_relationship_inv       — 1 - manager_satisfaction
#   [4] competitor_contact             — Recent recruiter contact 0 or 1
#
# Score < 0.5 → LIKELY TO STAY ✅
# Score ≥ 0.5 → FLIGHT RISK ⚠️
#
# Run : py run_talent_retention_risk_classifier.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "talent_retention_risk_classifier.onnx")

print(f"\nLoading talent_retention_risk_classifier.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "FLIGHT RISK ⚠️" if score >= 0.5 else "LIKELY TO STAY ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Talent Retention Risk Classifier — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Happy promoted employee", "values": [0.0, 0.1, 0.1, 0.1, 0.0], "expected": "LIKELY TO STAY"},
    {"label": "Underpaid plateaued", "values": [0.8, 0.9, 0.9, 0.7, 1.0], "expected": "FLIGHT RISK"},
    {"label": "Moderate dissatisfaction", "values": [0.5, 0.5, 0.6, 0.5, 0.0], "expected": "FLIGHT RISK"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: job_satisfaction_inv, compensation_gap, career_growth_inv, manager_relationship_inv, competitor_contact\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")

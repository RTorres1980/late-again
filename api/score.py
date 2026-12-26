"""Score plans with the published logistic model, straight from logistic.json.

This is the reference for the Postman API design: every example response there is made by this file.
"""

import json
import math
from pathlib import Path

import pandas as pd

from late_again.data import CATEGORY_FEATURES, clean, features

# API field -> column used by late_again.data
FIELDS = {"participants": "participants", "assetsStart": "assets_boy", "assetsEnd": "assets_eoy",
          "employeeContributions": "ee_contrib", "employerContributions": "er_contrib",
          "adminExpenses": "admin_fees", "otherExpenses": "other_expenses", "lateDepositAmount": "late_amt",
          "fidelityBond": "bond_amt", "correctiveDistributions": "corrective_dist"}
REQUIRED = ["planRef", "participants", "assetsStart", "assetsEnd", "employeeContributions", "lateDepositAmount",
            "fidelityBond", "industryCode", "state"]
PLAIN = {"late_now": "Late deposits reported this year", "late_before": "Late deposits reported the year before",
         "late_before_known": "Filed the year before", "late_share": "Late amount as a share of contributions",
         "log_late_amt": "Size of the late amount", "log_participants": "Number of participants",
         "log_assets": "Plan assets", "asset_growth": "Asset growth", "log_ee_contrib": "Employee contributions",
         "ee_per_participant": "Contributions per participant", "er_share": "Employer contributions",
         "fee_pct": "Fees", "bond_short": "Fidelity bond", "pii_ind": "Party-in-interest transactions",
         "corrective": "Corrective distributions", "auto_enroll": "Automatic enrollment",
         "qdia": "Default investment", "new_plan": "New plan", "sector": "Industry", "state": "State"}
NOTICE = "Compare plans by rank, not by the score itself. A high rank is a reason to ask a question, never evidence of wrongdoing."


def load(path):
    return json.loads(Path(path).read_text())


def filing(p, late):
    codes = "2E2J" + ("2S" if p.get("autoEnrollment") else "") + ("2T" if p.get("defaultInvestment") else "")
    row = {"ein": "100000000", "plan_num": "1", "state": p["state"], "naics": p["industryCode"], "feature_codes": codes,
           "ack_id": "1", "late_ind": "1" if late else "2", "pii_ind": "2", "bond_ind": "1" if p["fidelityBond"] else "2"}
    return clean(pd.DataFrame([row | {col: str(p.get(k, 0)) for k, col in FIELDS.items()}]))


def score(p, model):
    before = None if p.get("lateYearBefore") is None else filing(p, p["lateYearBefore"])
    x = features(filing(p, p["lateDepositAmount"] > 0), before).iloc[0]
    parts = {k: model["coef"][f"num__{k}"] * (float(x[k]) - v["mean"]) / v["scale"] for k, v in model["numeric"].items()}
    for k in CATEGORY_FEATURES:
        parts[k] = model["coef"].get(f"cat__{k}_{x[k]}", 0.0)
    logit = model["intercept"] + sum(parts.values())
    top = sorted(parts, key=lambda k: -abs(parts[k]))[:3]
    reasons = [{"factor": PLAIN[k], "effect": round(parts[k], 4)} for k in top]
    other = round(logit - round(model["intercept"], 4) - sum(r["effect"] for r in reasons), 4)
    return {"planRef": p["planRef"], "score": round(1 / (1 + math.exp(-logit)), 4),
            "simpleRuleFlag": p["lateDepositAmount"] > 0,
            "explanation": {"baseline": round(model["intercept"], 4), "reasons": reasons, "allOtherFactors": other}}


def rank(plans, model):
    rows = sorted((score(p, model) for p in plans), key=lambda r: -r["score"])
    return [{"rank": i + 1, "planRef": r["planRef"], "score": r["score"], "simpleRuleFlag": r["simpleRuleFlag"],
             "mainReason": r["explanation"]["reasons"][0]["factor"]} for i, r in enumerate(rows)]

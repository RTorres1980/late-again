"""Read Form 5500-SF filings and turn consecutive years into labelled examples.

One example is one 401(k) plan. Its features come from the filing for year t (and one fact from
year t-1). Its label comes from the filing for year t+1. Nothing from t+1 is ever a feature.
"""

import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://askebsa.dol.gov/FOIA%20Files/{y}/Latest/F_5500_SF_{y}_Latest.zip"

# Our name -> the column names the Department of Labor has used for it
FIELDS = {
    "ein": ["SF_SPONS_EIN"],
    "plan_num": ["SF_PLAN_NUM"],
    "state": ["SF_SPONS_US_STATE"],
    "naics": ["SF_BUSINESS_CODE"],
    "feature_codes": ["SF_TYPE_PENSION_BNFT_CODE"],
    "ack_id": ["ACK_ID"],
    "participants": ["SF_PARTCP_ACCOUNT_BAL_CNT", "SF_TOT_ACT_RTD_SEP_BENEF_CNT"],
    "assets_boy": ["SF_NET_ASSETS_BOY_AMT", "SF_TOT_ASSETS_BOY_AMT"],
    "assets_eoy": ["SF_NET_ASSETS_EOY_AMT", "SF_TOT_ASSETS_EOY_AMT"],
    "er_contrib": ["SF_EMPLR_CONTRIB_INCOME_AMT"],
    "ee_contrib": ["SF_PARTICIP_CONTRIB_INCOME_AMT"],
    "corrective_dist": ["SF_CORRECTIVE_DEEMED_DISTR_AMT"],
    "admin_fees": ["SF_ADMIN_SRVC_PROVIDERS_AMT"],
    "other_expenses": ["SF_OTH_EXPENSES_AMT"],
    "late_ind": ["SF_FAIL_TRANSMIT_CONTRIB_IND"],
    "late_amt": ["SF_FAIL_TRANSMIT_CONTRIB_AMT"],
    "pii_ind": ["SF_PARTY_IN_INT_NOT_RPTD_IND"],
    "bond_ind": ["SF_PLAN_INS_FDLTY_BOND_IND", "SF_FIDELITY_BOND_IND"],
    "bond_amt": ["SF_PLAN_INS_FDLTY_BOND_AMT", "SF_FIDELITY_BOND_AMT"],
}
TEXT = ["ein", "plan_num", "state", "naics", "feature_codes", "ack_id"]
INDICATORS = [k for k in FIELDS if k.endswith("_ind")]
MONEY = [k for k in FIELDS if k not in TEXT and k not in INDICATORS]
REQUIRED = ["ein", "plan_num", "feature_codes", "late_ind", "late_amt", "ee_contrib", "assets_eoy"]

NUMERIC_FEATURES = [
    "late_now", "late_before", "late_before_known", "late_share", "log_late_amt",
    "log_participants", "log_assets", "asset_growth", "log_ee_contrib", "ee_per_participant",
    "er_share", "fee_pct", "bond_short", "pii_ind", "corrective", "auto_enroll", "qdia", "new_plan",
]
CATEGORY_FEATURES = ["sector", "state"]
FEATURES = NUMERIC_FEATURES + CATEGORY_FEATURES


def read_zip(path, year: int) -> pd.DataFrame:
    """Load the columns we need from one year's zip, failing loudly if a required one is gone."""
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        with z.open(name) as f:
            header = list(pd.read_csv(f, nrows=0, encoding="latin-1").columns)
        rename = {}
        for key, options in FIELDS.items():
            col = next((c for c in options if c in header), None)
            if col:
                rename[col] = key
            elif key in REQUIRED:
                raise ValueError(f"{year}: no column found for '{key}' (looked for {options})")
            else:
                print(f"  {year}: optional column missing: {key}")
        with z.open(name) as f:
            df = pd.read_csv(f, usecols=list(rename), dtype=str, encoding="latin-1", low_memory=False)
    return df.rename(columns=rename)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep 401(k) plans that take worker contributions, one row per plan."""
    df = raw.copy()
    for k in FIELDS:
        if k not in df:
            df[k] = np.nan
    df = df[df["feature_codes"].fillna("").str.contains("2J")]
    for k in MONEY:
        df[k] = pd.to_numeric(df[k], errors="coerce")
    for k in INDICATORS:
        df[k] = df[k].astype("string").str.strip().str.upper().isin(["1", "Y", "YES", "TRUE"])
    df["plan_key"] = (df["ein"].fillna("").str.strip().str.zfill(9)
                      + df["plan_num"].fillna("").str.strip().str.zfill(3))
    df = df[df["ein"].fillna("").str.strip().str.contains(r"^\d+$")]
    # A plan can file more than once for a year (amendments, short years): the latest filing wins.
    df = df.sort_values("ack_id", na_position="first").drop_duplicates("plan_key", keep="last")
    return df.reset_index(drop=True)


def log10p(x):
    return np.log10(1 + x.clip(lower=0).fillna(0))


def features(now: pd.DataFrame, before: pd.DataFrame | None = None) -> pd.DataFrame:
    """Everything known about a plan once its year-t filing is in."""
    out = pd.DataFrame({"plan_key": now["plan_key"]})
    people = now["participants"].fillna(0)
    boy, eoy, ee = now["assets_boy"].fillna(0), now["assets_eoy"].fillna(0), now["ee_contrib"].fillna(0)
    late_amt = now["late_amt"].where(now["late_ind"], 0).fillna(0)
    out["late_now"] = now["late_ind"].astype(int)
    if before is None:
        out["late_before"], out["late_before_known"] = 0, 0
    else:
        earlier = before.set_index("plan_key")["late_ind"]
        found = now["plan_key"].map(earlier)
        out["late_before"] = found.fillna(False).astype(bool).astype(int)
        out["late_before_known"] = found.notna().astype(int)
    out["late_share"] = (late_amt / ee.where(ee > 0)).clip(0, 5).fillna(0)
    out["log_late_amt"] = log10p(late_amt)
    out["log_participants"] = log10p(people)
    out["log_assets"] = log10p(eoy)
    out["asset_growth"] = (eoy / boy.where(boy > 0) - 1).clip(-1, 5).fillna(0)
    out["log_ee_contrib"] = log10p(ee)
    out["ee_per_participant"] = (ee / people.where(people > 0)).clip(0, 50_000).fillna(0) / 1000
    out["er_share"] = (now["er_contrib"].fillna(0) / ee.where(ee > 0)).clip(0, 5).fillna(0)
    fees = now["admin_fees"].fillna(0) + now["other_expenses"].fillna(0)
    average = (boy + eoy) / 2
    out["fee_pct"] = (fees / average.where(average > 0) * 100).clip(0, 20).fillna(0)
    # ERISA section 412: a bond of 10% of assets, $1,000 to $500,000. Owner-only plans are skipped.
    needed = (boy.where(boy > 0, eoy) * 0.10).clip(1_000, 500_000)
    short = ~now["bond_ind"] | (now["bond_amt"].fillna(0) < needed * 0.95)
    out["bond_short"] = ((people > 2) & short).astype(int)
    out["pii_ind"] = now["pii_ind"].astype(int)
    out["corrective"] = (now["corrective_dist"].fillna(0) > 0).astype(int)
    codes = now["feature_codes"].fillna("")
    out["auto_enroll"] = codes.str.contains("2S").astype(int)
    out["qdia"] = codes.str.contains("2T").astype(int)
    out["new_plan"] = (boy <= 0).astype(int)
    out["sector"] = now["naics"].fillna("").str.strip().str[:2].where(lambda s: s.str.match(r"^\d\d$"), "??")
    out["state"] = now["state"].fillna("").str.strip().str.upper().where(lambda s: s.str.match(r"^[A-Z]{2}$"), "??")
    return out


def pair(before, now, after) -> pd.DataFrame:
    """Examples for one t -> t+1 step, limited to plans that filed in both years.

    late_next : the plan reported a late deposit for t+1.
    new_late  : the same, minus carry-forwards. The form tells plans to keep answering "yes" until an
                old failure is fully corrected, so a repeat with the identical dollar amount is treated
                as the old failure and not a new one. This is the label the models learn.
    """
    x = features(now, before)
    x["_amt_now"] = now["late_amt"].where(now["late_ind"]).values
    nxt = after[["plan_key", "late_ind", "late_amt"]].rename(columns={"late_ind": "late_next", "late_amt": "_amt_next"})
    x = x.merge(nxt, on="plan_key", how="inner", validate="one_to_one")
    same = (x["late_now"] == 1) & x["_amt_now"].notna() & (x["_amt_now"] == x["_amt_next"])
    x["late_next"] = x["late_next"].astype(int)
    x["carried"] = ((x["late_next"] == 1) & same).astype(int)
    x["new_late"] = ((x["late_next"] == 1) & ~same).astype(int)
    return x.drop(columns=["_amt_now", "_amt_next"])


def zip_path(folder, year) -> Path:
    return Path(folder) / f"F_5500_SF_{year}_Latest.zip"


def year_of(path) -> int:
    return int(re.search(r"(20\d\d)", Path(path).name).group(1))

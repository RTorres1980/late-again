"""Invented filings in the real file layout, so tests need no download and name no real employer."""

import io
import zipfile

import numpy as np
import pandas as pd

from late_again.data import zip_path


def write_years(folder, years, n=6000, seed=1):
    rng = np.random.default_rng(seed)
    size = rng.lognormal(2.5, 0.9, n).round() + 1
    habit = rng.beta(0.5, 9, n)
    ein = np.arange(100000000, 100000000 + n)
    state, naics = rng.choice(["UT", "CA", "TX", "NY"], n), rng.choice(["541110", "238210", "621111"], n)
    amt = np.zeros(n)
    for y in years:
        fresh = rng.random(n) < habit
        carry = (amt > 0) & (rng.random(n) < 0.2)
        amt = np.where(fresh, rng.integers(200, 9000, n), np.where(carry, amt, 0))
        late, assets = amt > 0, size * rng.lognormal(10, 0.6, n)
        df = pd.DataFrame({
            "ACK_ID": [f"{y}{i:08d}" for i in range(n)], "SF_SPONS_EIN": ein, "SF_PLAN_NUM": "001",
            "SF_SPONS_US_STATE": state, "SF_BUSINESS_CODE": naics, "SF_TYPE_PENSION_BNFT_CODE": "2E2J2T",
            "SF_PARTCP_ACCOUNT_BAL_CNT": size, "SF_NET_ASSETS_BOY_AMT": assets * 0.9, "SF_NET_ASSETS_EOY_AMT": assets,
            "SF_EMPLR_CONTRIB_INCOME_AMT": size * 1500, "SF_PARTICIP_CONTRIB_INCOME_AMT": size * 4000,
            "SF_CORRECTIVE_DEEMED_DISTR_AMT": 0, "SF_ADMIN_SRVC_PROVIDERS_AMT": 900, "SF_OTH_EXPENSES_AMT": 0,
            "SF_FAIL_TRANSMIT_CONTRIB_IND": np.where(late, "1", "2"),
            "SF_FAIL_TRANSMIT_CONTRIB_AMT": np.where(late, amt, np.nan),
            "SF_PARTY_IN_INT_NOT_RPTD_IND": "2", "SF_PLAN_INS_FDLTY_BOND_IND": "1",
            "SF_PLAN_INS_FDLTY_BOND_AMT": assets * 0.1})
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        with zipfile.ZipFile(zip_path(folder, y), "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(f"f_5500_sf_{y}_latest.csv", buf.getvalue())

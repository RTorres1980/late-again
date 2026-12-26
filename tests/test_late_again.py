import json

import numpy as np
import pandas as pd
import pytest

from late_again import data, run
from late_again.data import FEATURES, FIELDS, clean, features, pair
from late_again.evaluate import hits_at, metrics, paired_bootstrap

from .make_fake import write_years


def filing(ein, late=False, amt=None, ack="1", codes="2E2J", **kw):
    row = {k: None for k in FIELDS} | {
        "ein": str(ein), "plan_num": "1", "state": "UT", "naics": "541110", "feature_codes": codes, "ack_id": ack,
        "participants": "10", "assets_boy": "90000", "assets_eoy": "100000", "ee_contrib": "20000",
        "late_ind": "1" if late else "2", "late_amt": amt, "pii_ind": "2", "bond_ind": "1", "bond_amt": "10000"}
    return row | kw


def table(*rows):
    return clean(pd.DataFrame(rows))


def test_same_amount_is_a_carry_forward_not_new_lateness():
    now = table(filing(1, True, "500"), filing(2, True, "500"), filing(3), filing(4, True, "500"))
    after = table(filing(1, True, "500"), filing(2, True, "750"), filing(3, True, "500"), filing(4))
    p = pair(None, now, after).set_index("plan_key")
    assert p["late_next"].tolist() == [1, 1, 1, 0]
    assert p["carried"].tolist() == [1, 0, 0, 0]
    assert p["new_late"].tolist() == [0, 1, 1, 0]


def test_features_never_see_next_year():
    now = table(filing(1), filing(2))
    quiet = pair(None, now, table(filing(1), filing(2)))
    loud = pair(None, now, table(filing(1, True, "9"), filing(2, True, "9", assets_eoy="1")))
    pd.testing.assert_frame_equal(quiet[FEATURES], loud[FEATURES])


def test_latest_filing_wins_and_other_plan_types_are_dropped():
    t = table(filing(1, True, "5", ack="20240101"), filing(1, False, ack="20240601"), filing(2, codes="2E3D"))
    assert len(t) == 1 and not t["late_ind"].iloc[0]


def test_history_is_read_from_the_year_before():
    x = features(table(filing(1), filing(2), filing(3)), table(filing(1, True, "5"), filing(2)))
    assert x["late_before"].tolist() == [1, 0, 0]
    assert x["late_before_known"].tolist() == [1, 1, 0]


def test_bond_rule():
    x = features(table(filing(1), filing(2, bond_amt="100"), filing(3, bond_amt="100", participants="2")))
    assert x["bond_short"].tolist() == [0, 1, 0]


def test_ties_do_not_depend_on_row_order():
    y, s = np.array([1, 1, 0, 0]), np.zeros(4)
    assert hits_at(y, s, 2) == hits_at(y[::-1], s, 2) == 1.0
    assert hits_at(np.array([1, 0, 1, 0]), np.array([.9, .9, .1, .1]), 3) == pytest.approx(1.5)


def test_perfect_and_useless_scores():
    y = np.array([0] * 90 + [1] * 10)
    assert metrics(y, y.astype(float), {"x": 10})["precision@x"] == 1
    assert metrics(y, np.zeros(100), {"x": 10})["precision@x"] == pytest.approx(0.1)


def test_bootstrap_of_a_model_against_itself_is_zero():
    rng = np.random.default_rng(0)
    y, s = rng.integers(0, 2, 200), rng.random(200)
    assert paired_bootstrap(y, s, s, 20, rounds=20) == {"diff": 0, "low": 0, "high": 0}


def test_missing_required_column_fails_loudly(tmp_path):
    write_years(tmp_path, [2024], n=50)
    import zipfile
    p = data.zip_path(tmp_path, 2024)
    with zipfile.ZipFile(p) as z:
        text = z.read(z.namelist()[0]).decode().replace("SF_FAIL_TRANSMIT_CONTRIB_IND", "RENAMED")
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("x.csv", text)
    with pytest.raises(ValueError, match="late_ind"):
        data.read_zip(p, 2024)


def test_whole_run_on_invented_filings(tmp_path, monkeypatch):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setitem(run.GRID, "gradient boosting", [{"max_iter": 20}])
    years = [2020, 2021, 2022, 2023, 2024]
    write_years(tmp_path, years)
    run.main(["--data", str(tmp_path), "--out", str(tmp_path / "out")])
    r = json.loads((tmp_path / "out/results.json").read_text())
    assert set(r["results"]) == set(run.GRID)
    # The invented employers have habits, so any fitted score should beat a coin toss.
    assert all(v["roc_auc"] > 0.55 for v in r["results"].values())

    # The JSON export must reproduce the fitted logistic model.
    m = json.loads((tmp_path / "out/logistic.json").read_text())
    f = {y: clean(data.read_zip(data.zip_path(tmp_path, y), y)) for y in years}
    both = pd.concat([pair(f[2020], f[2021], f[2022]), pair(f[2021], f[2022], f[2023])], ignore_index=True)
    test = pair(f[2022], f[2023], f[2024]).head(50)
    z = np.full(len(test), m["intercept"])
    for k, v in m["numeric"].items():
        z += m["coef"][f"num__{k}"] * (test[k] - v["mean"]) / v["scale"]
    for k in data.CATEGORY_FEATURES:
        z += np.array([m["coef"].get(f"cat__{k}_{v}", 0.0) for v in test[k]])
    params = r["results"]["logistic regression"]["params"]
    fitted = run.BUILDERS["logistic regression"](**params).fit(both, both["new_late"].to_numpy())
    np.testing.assert_allclose(1 / (1 + np.exp(-z)), fitted.score(test), rtol=1e-6)


@pytest.mark.parametrize("key, ok", [("a1" * 20, True), ("wandb_v1_" + "A9" * 40, True), ("https://wandb.ai/authorize", False),
                                     ("forge.coreweave.com/wandb/authorize", False), ("coreweave_v1_" + "A9" * 40, True),
                                     ("a1" * 10 + " " + "a1" * 10, False), ("abc", False), ("a-" * 20, False)])
def test_key_check(key, ok):
    from late_again.checkkey import problem
    assert (problem(key) is None) == ok


def test_api_examples_come_from_the_published_model():
    from api import build
    here = build.HERE
    assert json.loads((here / "openapi.json").read_text()) == json.loads(json.dumps(build.spec()))
    assert json.loads((here / "collection.json").read_text()) == json.loads(json.dumps(build.collection()))
    assert [p["planRef"] for p in build.RANKED["ranking"]] == ["PLAN-A", "PLAN-B", "PLAN-C"]

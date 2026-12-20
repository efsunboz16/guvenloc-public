"""AerialVL tek koşu kilidi: taslak ön-kayıtla durur; ölçüt kararı bütün parçalara bakar (veri ve GPU gerekmez)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

pytest.importorskip("torch")


@pytest.fixture(scope="module")
def run():
    spec = importlib.util.spec_from_file_location("avlrun", Path("scripts/99_aerialvl_run.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["avlrun"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("status", ["draft", None, "run"])
def test_requires_registration(run, status):
    with pytest.raises(SystemExit, match="ön-kayıt"):
        run.require_registered({"status": status})


def test_registered_passes(run):
    run.require_registered({"status": "registered"})


def test_verdict_needs_all_parts(run):
    crit = yaml.safe_load(Path("configs/aerialvl_prereg.yaml").read_text(encoding="utf-8"))["criteria"]
    ok = {"far_neg": 0.04, "coverage": 0.9, "coverage_hard": 0.89}
    res = {"filter": {"7": {"pooled": {"reduction": 0.5, "wilcoxon_p": 0.2, "coverage7": 0.95}}},
           "conformal": {"pooled": {"6": ok | {"coverage_hard": 0.5}, "6-tuzak": ok | {"far_neg": 0.056, "far_neg_cp": [0.042, 0.073]}}}}
    v = run.verdicts(res, crit)
    assert (v["E1"]["ok"], v["E2"]["ok"], v["E3"]["ok"]) == (False, False, True)
    res["conformal"]["pooled"]["6-tuzak"]["far_neg_cp"] = [0.051, 0.08]      # GA alt sınırı α'nın üstünde → tutmaz
    assert not run.verdicts(res, crit)["E3"]["ok"]

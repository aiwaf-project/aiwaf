"""The Python side of the cases both Rust pipelines run: tests/fixtures/pipeline_cases.json."""
import json
from pathlib import Path

import pytest

rust = pytest.importorskip("aiwaf_rust")

SHARED = json.loads((Path(__file__).parents[1] / "fixtures" / "pipeline_cases.json").read_text(encoding="utf-8"))
START = 1000.0


def statuses(case, data_dir):
    engine = rust.NativeCSVPipeline(json.dumps({
        "data_dir": str(data_dir), "exempt_paths": [], "rate_backend": "memory", "honeypot_backend": "memory",
        **case["profile"]}))
    result = []
    for given in case["requests"]:
        request = {**SHARED["defaults"]["request"], **given}
        headers = {**({} if request.get("bare") else SHARED["defaults"]["browser"]), **request.get("headers", {}),
                   "AIWAF_COUNTRY": request["country"]}
        if "crawler" in request:
            headers["AIWAF_CRAWLER"] = request["crawler"]
        method, methods = request["method"], request.get("methods", ["GET", "POST"])
        now, rate = START + request["at"], request.get("rate", {})
        context, refused, _ = engine.begin(
            request["ip"], request["path"], method, headers, request["query"].encode(), request["body"].encode(),
            request["exists"], "GET" in methods, "POST" in methods, method in methods, request["authenticated"],
            set(request.get("disabled", ())), False, now, "2026-10-12T00:00:00+00:00", request.get("exhausted", False),
            None, rate.get("window"), rate.get("max"), rate.get("flood"))
        sent, _ = engine.finish(context, refused or request["app"], now, "0")
        result.append(refused or sent)
    return result


@pytest.mark.parametrize("case", SHARED["cases"], ids=lambda case: f"{case['group']}: {case['name']}")
def test_pipeline_case(case, tmp_path):
    assert statuses(case, tmp_path) == case.get("expected", case.get("python"))


def test_differences_are_real_and_explained():
    names = [case["name"] for case in SHARED["cases"]]
    assert len(set(names)) == len(names)
    for case in SHARED["cases"]:
        if "expected" in case:
            assert not {"python", "node", "difference"} & set(case), case["name"]
        else:
            assert case["python"] != case["node"] and case["difference"], case["name"]

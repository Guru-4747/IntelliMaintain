"""Run every file in data/test_signals through the same path as the app and check it against manifest.csv.

Path per file: load (csv/txt/npy/mat) -> auto-detect fs and rpm -> length check -> classifier ->
physics cross-check -> final fault type (offline answer generator, no LLM calls, no retrieval).

Usage:
  python scripts/make_test_signals.py              # once, creates the files
  python scripts/run_test_signals.py               # cross-load model (3 HP files unseen) - honest test
  python scripts/run_test_signals.py --app-model   # the model the app uses by default (trained on all loads)
Writes reports/test_signals_results.csv and prints a summary.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")
from intellimaintain import config  # noqa: E402
from intellimaintain.agent.agent import DiagnosisAgent  # noqa: E402
from intellimaintain.agent.llm import LLM  # noqa: E402
from intellimaintain.ml import autodetect, classifier as clf  # noqa: E402
from intellimaintain.ml.signal_io import load_signal  # noqa: E402

DIR = config.ROOT / "data" / "test_signals"


def run_one(row: pd.Series, agent: DiagnosisAgent) -> dict:
    path = DIR / row["file"]
    out = {"file": row["file"], "group": row["group"], "true_label": row["true_label"]}
    try:
        s = load_signal(path, path.name)
        x = np.asarray(s.x, dtype=np.float64)
        det = autodetect.detect(x, path.name, fs_file=s.fs, rpm_file=s.rpm)
        out.update(fs=det.fs, fs_source=det.fs_source, rpm=round(det.rpm, 1), rpm_source=det.rpm_source)
        if len(x) < config.WINDOW * max(1, det.fs // config.FS):  # same rule as the app
            raise ValueError(f"signal too short ({len(x)} samples)")
        d = agent.run("What is the condition of this bearing?", signal=x, fs=det.fs, rpm=det.rpm)
        ml = d.ml_result
        out.update(ml_label=ml.label, confidence=ml.confidence, anomaly=ml.anomaly_score, final_fault=d.fault_type,
                   fault_source=d.fault_source,
                   physics=d.fault_frequencies.consistency if d.fault_frequencies else "not_run", error="")
    except Exception as e:  # noqa: BLE001 - an error is a valid outcome for the edge cases
        out.update(final_fault="ERROR", error=f"{type(e).__name__}: {e}"[:120])

    exp_fault, exp_label, got = row["expect_fault"], row["expect_label"], out["final_fault"]
    if exp_fault == "ERROR":
        status = "refused (expected)" if got == "ERROR" else "NOT refused"
    elif got == "ERROR":
        status = "CRASH"
    elif exp_fault == "ANY":
        status = "ok"
    elif str(row["expect_fs"]).isdigit() and out.get("fs") != int(row["expect_fs"]):
        status = "WRONG fs"
    elif got == exp_fault:
        status = "type ok, size label wrong" if exp_label and out.get("ml_label") != exp_label else "correct"
    elif got == "Unknown":
        status = "abstained (flagged)"   # safe: no wrong claim, analyst asked to verify
    else:
        status = "WRONG"                 # confidently wrong fault type - the outcome that must not happen
    out["status"] = status
    out["passed"] = status in ("correct", "refused (expected)", "ok")
    if row["expect_rpm"] != "" and "rpm" in out:  # reported, not required: rpm may legitimately be estimated
        out["rpm_within_3pct"] = abs(out["rpm"] - float(row["expect_rpm"])) <= 0.03 * float(row["expect_rpm"])
    out["purpose"] = row["purpose"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--app-model", action="store_true", help="use the app's default model instead of cross-load")
    a = ap.parse_args()
    if not (DIR / "manifest.csv").exists():
        sys.exit("No test signals. Run: python scripts/make_test_signals.py")
    clf.ACTIVE_MODEL_PATH = clf.MODEL_PATH if a.app_model else clf.CROSSLOAD_MODEL_PATH
    manifest = pd.read_csv(DIR / "manifest.csv", dtype=str, keep_default_na=False)
    agent = DiagnosisAgent(LLM("offline"), use_ml=True, retrieval="none")
    try:
        res = pd.DataFrame([run_one(r, agent) for _, r in manifest.iterrows()])
    finally:
        clf.ACTIVE_MODEL_PATH = clf.MODEL_PATH
    out = config.REPORTS_DIR / "test_signals_results.csv"
    res.to_csv(out, index=False)

    cols = ["file", "ml_label", "confidence", "anomaly", "final_fault", "physics", "fs", "rpm", "status"]
    with pd.option_context("display.width", 200, "display.max_colwidth", 42):
        print(res[[c for c in cols if c in res]].to_string(index=False))
    print("\nOutcomes by group:")
    print(pd.crosstab(res.group, res.status, margins=True, margins_name="total").to_string())
    wrong = res.status.isin(["WRONG", "WRONG fs", "CRASH", "NOT refused"])
    print(f"\nFully correct: {int(res.passed.sum())}/{len(res)}  ·  confidently wrong / crash: {int(wrong.sum())}  ·  "
          f"model: {'app default (all loads)' if a.app_model else 'cross-load (3 HP unseen)'}  ·  saved {out.name}")
    for _, r in res[~res.passed].iterrows():
        print(f"  {r.status:26s} {r.file}: final={r.final_fault} ML={r.get('ml_label', '')} "
              f"physics={r.get('physics', '')} {r.get('error', '') or ''}")
    sys.exit(1 if wrong.any() else 0)


if __name__ == "__main__":
    main()

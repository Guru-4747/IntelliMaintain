"""Integrity checks for the evaluation set eval/test_cases.csv (no data download or models needed)."""
from pathlib import Path

import pytest

from intellimaintain import config
from intellimaintain.evaluation.evaluate import load_cases
from intellimaintain.ml import cwru

CORPUS = Path(config.EVAL_DIR).parent / "data" / "corpus"
CATEGORIES = {"diagnosis", "adversarial", "knowledge", "out_of_scope"}
FAULT_TYPES = {"Normal", "Inner race", "Outer race", "Ball"}


@pytest.fixture(scope="module")
def cases():
    return load_cases()


def test_case_ids_and_questions_are_unique(cases):
    assert cases["case_id"].is_unique
    assert cases["question"].str.strip().str.lower().is_unique


def test_every_case_has_a_known_category(cases):
    assert set(cases["category"]) <= CATEGORIES


def test_signal_cases_use_only_unseen_3hp_recordings(cases):
    """The cross-load classifier is trained on 0-2 HP; any other recording would leak training data."""
    sig = cases[cases["cwru_file"] != ""]
    assert len(sig) > 0
    for _, r in sig.iterrows():
        c = cwru.BY_NUMBER[int(r["cwru_file"])]
        assert c.load_hp == 3, f"{r['case_id']} uses {c.number}.mat at {c.load_hp} HP"
        assert cwru.fault_type_of(c.label) == r["fault_type"], r["case_id"]


def test_fault_type_matches_category(cases):
    for _, r in cases.iterrows():
        if r["category"] in ("diagnosis",):
            assert r["fault_type"] in FAULT_TYPES and r["cwru_file"], r["case_id"]
        elif r["category"] == "out_of_scope":
            assert r["fault_type"] == "Unknown" and not r["relevant_sources"], r["case_id"]
        elif r["category"] == "knowledge":
            assert r["fault_type"] == "N/A" and not r["cwru_file"], r["case_id"]


def test_key_facts_are_grounded_in_the_cited_sources(cases):
    texts = {p.name: p.read_text(encoding="utf-8").lower() for p in CORPUS.glob("*.md")}
    for _, r in cases.iterrows():
        sources = [s for s in r["relevant_sources"].split(";") if s]
        for s in sources:
            assert s in texts, f"{r['case_id']}: unknown source {s}"
        if sources:
            text = " ".join(texts[s] for s in sources)
            for key in (k.strip() for k in r["key_facts"].split(";") if k.strip()):
                assert key in text, f"{r['case_id']}: key fact '{key}' not found in {sources}"

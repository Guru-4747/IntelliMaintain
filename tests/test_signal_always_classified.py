"""A loaded signal must always be classified and physics-checked, whatever the planner or tool-call limit."""
import numpy as np
import pytest

from intellimaintain import config
from intellimaintain.agent import agent as ag
from intellimaintain.agent.agent import DiagnosisAgent
from intellimaintain.agent.llm import LLM
from intellimaintain.ml import cwru


@pytest.fixture(scope="module")
def ir_signal():
    try:
        x = cwru.load_file(cwru.BY_NUMBER[108])
    except FileNotFoundError:
        pytest.skip("CWRU data not downloaded")
    return x[: 2 * config.FS]


@pytest.mark.parametrize("max_steps", [1, 2])
def test_low_step_limit_still_classifies_and_checks_physics(ir_signal, max_steps):
    d = DiagnosisAgent(LLM("offline"), retrieval="none", max_steps=max_steps).run(
        "What is the condition of this bearing?", signal=ir_signal, rpm=1730)
    assert d.ml_result is not None and d.ml_result.label == "IR_007"
    assert d.fault_frequencies is not None
    assert d.fault_type == "Inner race"


def test_essential_tools_bypass_the_step_limit():
    assert set(ag.ESSENTIAL_TOOLS) == {"classify_signal", "fault_frequency_calc"}


def test_no_signal_means_no_classifier():
    d = DiagnosisAgent(LLM("offline"), retrieval="none").run("What causes inner race faults?")
    assert d.ml_result is None

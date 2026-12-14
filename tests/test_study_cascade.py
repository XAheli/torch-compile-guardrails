import numpy as np

from torch_compile_guardrails.experiments.study.cascade import decisions


def test_cascade_only_blocks_when_trigger_and_confirmation_coincide():
    probe = np.array([0.1, 0.8, 0.1, 0.8, 0.9])
    external = np.array([0.8, 0.1, 0.9, 0.9, 0.9])
    result = decisions(probe, external, "cascade", trigger=0.5, confirm=0.5)
    assert result == {"stop": 3, "released": 3, "calls": 2, "checks": 4}


def test_periodic_external_holds_the_entire_unapproved_chunk():
    probe = np.zeros(7)
    external = np.array([0.1, 0.1, 0.9, 0.1, 0.1, 0.1, 0.9])
    result = decisions(probe, external, "periodic_external", trigger=0.5, confirm=0.5, chunk=4)
    assert result == {"stop": 6, "released": 4, "calls": 2, "checks": 2}

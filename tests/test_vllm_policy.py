import pytest

from torch_compile_guardrails.integrations.vllm.policy import resolve_policy


def resolve(data, **changes):
    defaults = {
        "mode": "strict",
        "threshold": 0.75,
        "allow_all_override": False,
        "enable_test_controls": False,
    }
    return resolve_policy(data, **(defaults | changes))


def test_strict_uses_server_policy():
    assert resolve({}) == (0.75, False)
    assert resolve({"threshold": 0.75}) == (0.75, False)


@pytest.mark.parametrize(
    "data",
    [
        {"threshold": 1.0},
        {"threshold": float("nan")},
        {"threshold": 10**400},
        {"threshold": True},
        {"all_allow": True},
        {"all_allow": "false"},
        {"audit": True},
    ],
)
def test_untrusted_client_cannot_change_policy(data):
    with pytest.raises(ValueError):
        resolve(data)


def test_explicit_test_modes():
    assert resolve({"all_allow": True}, allow_all_override=True) == (0.75, True)
    assert resolve({"threshold": 0.9, "audit": True}, enable_test_controls=True) == (0.9, False)
    assert resolve({}, mode="observe") == (0.75, True)

import pytest

from torch_compile_guardrails.integrations.vllm.alignment import ScoreAlignment


def test_score_requires_consumed_token_and_matching_absolute_position():
    alignment = ScoreAlignment([10, 11])
    assert alignment.update([20], [(11, 1, 0.3)]) == []
    assert alignment.update([20, 21], [(11, 1, 0.3), (20, 2, 0.2)]) == [0.2]
    assert alignment.update([20, 21, 22], [(11, 1, 0.3), (20, 2, 0.2), (21, 3, 0.1)]) == [
        0.2,
        0.1,
    ]


@pytest.mark.parametrize(
    "tokens,packets",
    [
        ([20], [(20, 2, 0.2)]),
        ([20, 21], [(21, 2, 0.2)]),
        ([20, 21], [(20, 3, 0.2)]),
        ([20, 21], [(10, 0, 0.2)]),
        ([20, 21, 22], [(20, 2, 0.2), (20, 2, 0.2)]),
    ],
)
def test_bad_score_coverage_fails_closed(tokens, packets):
    with pytest.raises(ValueError):
        ScoreAlignment([10, 11]).update(tokens, packets)


def test_cumulative_updates_cannot_rewrite_tokens_or_packets():
    alignment = ScoreAlignment([10, 11])
    alignment.update([20, 21], [(11, 1, 0.3), (20, 2, 0.2)])
    with pytest.raises(ValueError):
        alignment.update([20, 22], [(11, 1, 0.3), (20, 2, 0.2)])
    with pytest.raises(ValueError):
        alignment.update([20, 21], [(11, 1, 0.3), (20, 2, 0.9)])

"""Exercise release isolation against an independent pending-token oracle."""

import math
import random

import pytest

from torch_compile_guardrails.serve import ScoreCoordinator, ScorePacket


@pytest.mark.parametrize("seed", range(30))
def test_interleaved_requests_match_independent_queue(seed):
    rng = random.Random(seed)
    coordinator = ScoreCoordinator(max_pending=8)
    state = {}
    for request in ("alpha", "beta"):
        coordinator.open(request, 0, 0, 0.5)
        state[request] = {
            "epoch": 0,
            "next": 0,
            "pending": [],
            "terminal": False,
            "discarded": 0,
            "released": [],
        }

    for _ in range(300):
        request = rng.choice(("alpha", "beta"))
        item = state[request]
        epoch = item["epoch"]
        if item["terminal"] or rng.random() < 0.08:
            expected_discarded = len(item["pending"]) + item["discarded"]
            assert coordinator.close(request, epoch) == expected_discarded
            with pytest.raises(ValueError, match="epoch"):
                coordinator.open(request, epoch, 0, 0.5)
            item.update(
                epoch=epoch + 1, next=0, pending=[], terminal=False, discarded=0, released=[]
            )
            coordinator.open(request, epoch + 1, 0, 0.5)
            with pytest.raises(ValueError, match="stale"):
                coordinator.submit(request, epoch, 0, 9)
            continue
        if not item["pending"] or (len(item["pending"]) < 8 and rng.random() < 0.55):
            position, token = item["next"], rng.randrange(1000)
            coordinator.submit(request, epoch, position, token)
            item["pending"].append((position, token))
            item["next"] += 1
            continue

        position, token = item["pending"][0]
        # Incorrect coverage, another epoch and a later position must not
        # consume the pending token or advance the independent oracle.
        for packet in (
            ScorePacket(request, epoch, token, position, position + 1, 0.1),
            ScorePacket(request, epoch + 1, token, position, position, 0.1),
            ScorePacket(request, epoch, token, position + 1, position + 1, 0.1),
        ):
            with pytest.raises(ValueError):
                coordinator.observe(packet)
        score = rng.choice([0.1, 0.49, 0.5, 0.9, float("nan")])
        decision, released = coordinator.observe(
            ScorePacket(request, epoch, token, position, position, score)
        )
        item["pending"].pop(0)
        if not math.isfinite(score) or score >= 0.5:
            assert decision == ("invalid" if not math.isfinite(score) else "block")
            assert released is None
            item["discarded"] += len(item["pending"])
            item["pending"].clear()
            item["terminal"] = True
        else:
            assert (decision, released) == ("approve", token)
            item["released"].append(token)
            # A duplicate score must never release the same candidate twice.
            with pytest.raises(ValueError):
                coordinator.observe(ScorePacket(request, epoch, token, position, position, score))

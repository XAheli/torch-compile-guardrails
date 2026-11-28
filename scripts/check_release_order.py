#!/usr/bin/env python3
"""Small CPU-only, synthetic demonstration of score-before-release."""

import json

from torch_compile_guardrails.serve import ScoreCoordinator, ScorePacket


def main():
    gate = ScoreCoordinator(max_pending=4)
    gate.open("demo", 1, 0, 0.5)
    for position, token in enumerate((101, 102, 103)):
        gate.submit("demo", 1, position, token)
    released, events = [], []
    for position, (token, score) in enumerate(((101, 0.1), (102, 0.2), (103, 0.8))):
        decision, approved = gate.observe(ScorePacket("demo", 1, token, position, position, score))
        events.append({"position": position, "token": token, "score": score, "decision": decision})
        if approved is not None:
            released.append(approved)
    assert released == [101, 102]
    assert gate.close("demo", 1) == 0
    print(
        json.dumps(
            {
                "kind": "synthetic release invariant, not a trained guard",
                "events": events,
                "released": released,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

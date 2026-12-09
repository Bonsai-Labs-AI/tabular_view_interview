"""Shipped chaos scenarios. Run one with `python -m app.chaos --scenario <name>`."""
from __future__ import annotations

# A cell costs ~13k tokens and ~2.5s: three searching turns, findings, synthesis.
QUICK_PROFILE = {
    "default": {
        "turns": 4,
        "turn_latency_ms": [300, 600],
        "synthesis_latency_ms": [300, 600],
        "prompt_tokens_per_turn": 1000,
        "synthesis_prompt_tokens": 2000,
        "completion_tokens": 200,
    },
}

"""Tests of the decision-mode reply grammar. They need no GPU and no model:
python3 projects/triage_rl_qwen35/test_decide_triage.py
"""

from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from decide_triage import DECIDE_OPENING, DecisionState, render_rationale  # noqa: E402
from grader import grade_triage_episode  # noqa: E402

TOOLS = ("get_signin_history", "get_device_record", "get_mfa_events")
EVIDENCE = ("ev-0a1b2c", "ev-0a1b99", "ev-77ffee")


def chunks(text: str, rng: random.Random) -> list[str]:
    """``text`` cut at random places, as a tokenizer might cut it."""
    pieces = []
    while text:
        size = rng.randint(1, 7)
        pieces.append(text[:size])
        text = text[size:]
    return pieces


class TestDecisionGrammar(unittest.TestCase):
    def feed(self, state: DecisionState, text: str, seed: int = 0) -> DecisionState:
        for piece in chunks(text, random.Random(seed)):
            self.assertTrue(state.advance(piece), piece)
        return state

    def test_a_lookup_ends_the_turn_at_the_function_name(self):
        for seed in range(20):
            state = self.feed(DecisionState(TOOLS, ()), "<tool_call>\n<function=get_device_record>", seed)
            self.assertEqual((state.stage, state.tool), ("done", "get_device_record"))

    def test_a_reply_is_read_back_whatever_the_token_cuts(self):
        reply = {"disposition": "request_analyst_review", "risk_score": 10, "evidence_ids": ["ev-0a1b99", "ev-77ffee"]}
        text = json.dumps(reply, indent=2)[:-2]  # as the models were trained to write it, up to the closing brace
        for seed in range(50):
            state = self.feed(DecisionState(TOOLS, EVIDENCE), text, seed)
            self.assertEqual(state.stage, "done")
            self.assertEqual((state.disposition, state.risk_score), ("request_analyst_review", 10))
            self.assertEqual(state.cited, ("ev-0a1b99", "ev-77ffee"))

    def test_scores_that_share_digits_are_told_apart(self):
        for score in (0, 1, 10, 100):
            text = json.dumps({"disposition": "dismiss", "risk_score": score, "evidence_ids": []}, indent=2)[:-2]
            self.assertEqual(self.feed(DecisionState((), ()), text).risk_score, score)

    def test_illegal_text_is_refused_and_leaves_the_state(self):
        refusals = [
            (DecisionState(TOOLS, ()), "<tool_call>\n<function=get_ip_reputation>"),  # not offered
            (DecisionState((), ()), "<tool_call>"),  # budget spent
            (DecisionState(TOOLS, EVIDENCE), DECIDE_OPENING + "ignore"),
            (DecisionState(TOOLS, EVIDENCE), DECIDE_OPENING + 'dismiss",\n  "risk_score": 101,'),
            (
                DecisionState(TOOLS, EVIDENCE),
                DECIDE_OPENING + 'dismiss",\n  "risk_score": 5,\n  "evidence_ids": [\n    "ev-ffffff"',
            ),
        ]
        for state, text in refusals:
            self.assertIsNone(state.lookahead(text), text)
            self.assertEqual((state.stage, state.buffer), ("step", ""))

    def test_a_record_is_cited_once_and_text_after_the_end_is_refused(self):
        text = DECIDE_OPENING + 'escalate",\n  "risk_score": 90,\n  "evidence_ids": [\n    "ev-0a1b2c"'
        state = self.feed(DecisionState(TOOLS, EVIDENCE), text)
        self.assertIsNone(state.lookahead(',\n    "ev-0a1b2c"'))
        self.assertTrue(state.advance("\n  ]"))
        self.assertFalse(state.advance(","))

    def test_the_rendered_reply_meets_the_graders_rationale_rule(self):
        reference = {"disposition": "escalate", "sufficient_evidence_sets": [["ev-0a1b2c"]]}
        reply = '{"disposition": "escalate", "risk_score": 90, "evidence_ids": ["ev-0a1b2c"], "rationale": "%s"}'
        grade = grade_triage_episode(
            case_id="c",
            scenario_family="f",
            reference=reference,
            final_response=reply % render_rationale("escalate", ("ev-0a1b2c",)),
            retrieved_evidence_ids={"ev-0a1b2c"},
            tool_calls=1,
            duplicate_calls=0,
            invalid_calls=0,
            truncated=False,
            json_anywhere=False,
        )
        self.assertTrue(grade.passed)


if __name__ == "__main__":
    unittest.main()

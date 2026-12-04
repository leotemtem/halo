"""In-image test of the ``alert_triage`` environment through Halo's own reset, step and grading path.

It imports Halo, so it runs in the Halo image and not on the host:
  python3 projects/triage_rl_qwen35/test_halo_env.py -v
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import halo_env  # noqa: E402
from build_triage_data import build_env_row  # noqa: E402
from scenarios import generate_all_cases  # noqa: E402
from tools import DEFAULT_MAX_CALLS  # noqa: E402

from halo.environments.registry import build_environment  # noqa: E402

CASES = generate_all_cases()["dev"]


def _tool_call(index: int, tool: str, arguments: dict) -> dict:
    return {"id": f"call_{index}", "type": "function", "function": {"name": tool, "arguments": json.dumps(arguments)}}


def _final_reply(case: dict, evidence_ids: list[str]) -> str:
    reference = case["reference"]
    return json.dumps(
        {
            "disposition": reference["disposition"],
            "risk_score": reference["risk_score"],
            "evidence_ids": evidence_ids,
            "rationale": reference["gold_rationale"],
        }
    )


class TestAlertTriageEnvironment(unittest.TestCase):
    def setUp(self) -> None:
        self.environment = build_environment(halo_env.ENVIRONMENT_TYPE, {"max_tool_calls": DEFAULT_MAX_CALLS})

    def _reset(self, case: dict) -> int:
        row = build_env_row(case)
        episode_ids, steps = self.environment.reset([row["prompt"]], [{"answer": row["answer"]}])
        self.assertFalse(steps[0].done)
        return episode_ids[0]

    def test_reference_investigation_runs_real_tools_and_grades_a_pass(self) -> None:
        case = next(c for c in CASES if c["chained_device_lookup"] and c["variant"] == "incident")
        episode = self._reset(case)
        for index, (tool, arguments) in enumerate(case["reference"]["recommended_tools"]):
            step = self.environment.step([episode], [""], [{"tool_calls": [_tool_call(index, tool, arguments)]}])[0]
            self.assertFalse(step.done)
            self.assertEqual(step.observation[-1]["role"], "tool")
        trajectory = self.environment.get_trajectories([episode])[0]
        session = trajectory.info["replay_session"]
        self.assertEqual(len(session.call_history), len(case["reference"]["recommended_tools"]))
        cited = next(
            s for s in case["reference"]["sufficient_evidence_sets"] if set(s) <= session.retrieved_evidence_ids
        )
        final = self.environment.step([episode], [_final_reply(case, cited)], [{}])[0]
        self.assertTrue(final.done)
        self.assertTrue(trajectory.info["triage_grade"].passed)
        self.assertEqual(self.environment.rollout_metrics(trajectory)["outcome/strict_pass"], 1.0)
        self.assertEqual(self.environment.rollout_metrics(trajectory)["outcome/retrieved_sufficient"], 1.0)

    def test_two_concurrent_episodes_read_their_own_snapshots(self) -> None:
        first, second = CASES[0], next(c for c in CASES if c["group_id"] != CASES[0]["group_id"])
        episodes = [self._reset(first), self._reset(second)]
        calls = [
            {"tool_calls": [_tool_call(0, "get_ip_reputation", {"ip_address": case["alert"]["source_ip"]})]}
            for case in (first, second)
        ]
        steps = self.environment.step(episodes, ["", ""], calls)
        for case, step in zip((first, second), steps, strict=True):
            self.assertIn(case["alert"]["source_ip"], step.observation[-1]["content"])

    def test_a_call_past_the_budget_is_refused_and_the_final_reply_still_counts(self) -> None:
        case = next(c for c in CASES if not c["chained_device_lookup"] and c["variant"] == "benign")
        episode = self._reset(case)
        lookup = ("get_ip_reputation", {"ip_address": case["alert"]["source_ip"]})
        path = [*case["reference"]["recommended_tools"], lookup, lookup][: DEFAULT_MAX_CALLS + 1]
        for index, (tool, arguments) in enumerate(path):
            self.environment.step([episode], [""], [{"tool_calls": [_tool_call(index, tool, arguments)]}])
        trajectory = self.environment.get_trajectories([episode])[0]
        session = trajectory.info["replay_session"]
        self.assertEqual(len(session.call_history), DEFAULT_MAX_CALLS)
        self.assertEqual(session.invalid_calls, 1)
        cited = next(
            s for s in case["reference"]["sufficient_evidence_sets"] if set(s) <= session.retrieved_evidence_ids
        )
        final = self.environment.step([episode], [_final_reply(case, cited)], [{}])[0]
        self.assertTrue(final.done)
        self.assertTrue(trajectory.info["triage_grade"].disposition_correct)

    def test_a_deciding_set_retrieved_and_left_uncited_still_counts_as_retrieved(self) -> None:
        case = next(c for c in CASES if not c["chained_device_lookup"])
        episode = self._reset(case)
        for index, (tool, arguments) in enumerate(case["reference"]["recommended_tools"]):
            self.environment.step([episode], [""], [{"tool_calls": [_tool_call(index, tool, arguments)]}])
        self.environment.step([episode], [_final_reply(case, [])], [{}])
        metrics = self.environment.rollout_metrics(self.environment.get_trajectories([episode])[0])
        self.assertEqual(metrics["outcome/retrieved_sufficient"], 1.0)
        self.assertEqual(metrics["outcome/sufficient_evidence"], 0.0)


if __name__ == "__main__":
    unittest.main()

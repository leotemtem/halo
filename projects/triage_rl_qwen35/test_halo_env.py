"""In-image test of the ``alert_triage`` environment through Halo's own reset, step and grading path.

It imports Halo, so it runs in the Halo image and not on the host:
  python3 projects/triage_rl_qwen35/test_halo_env.py -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import halo_env  # noqa: E402
import yaml  # noqa: E402
from build_triage_data import (  # noqa: E402
    SANITY_BLOCKS,
    build_env_row,
    save_split_dataset,
    verify_pool_dataset,
)
from scenarios import generate_all_cases, generate_rl_train_cases  # noqa: E402
from tools import DEFAULT_MAX_CALLS  # noqa: E402

from halo.environments.registry import build_environment  # noqa: E402

FROZEN = generate_all_cases()
CASES = FROZEN["dev"]
POOL = generate_rl_train_cases(FROZEN)
RECIPE = yaml.safe_load((SCRIPT_DIR / "configs" / "env-grpo-qwen3.5-9b-triage.yaml").read_text(encoding="utf-8"))


def _tool_call(index: int, tool: str, arguments: dict) -> dict:
    return {"id": f"call_{index}", "type": "function", "function": {"name": tool, "arguments": json.dumps(arguments)}}


def _final_reply(case: dict, evidence_ids: list[str], disposition: str | None = None) -> str:
    reference = case["reference"]
    return json.dumps(
        {
            "disposition": disposition or reference["disposition"],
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

    def test_a_dismissal_and_a_review_citing_one_deciding_set_differ_in_the_objective_alone(self) -> None:
        case = next(c for c in POOL if c["id"] == SANITY_BLOCKS["a"][0])
        self.environment = build_environment(
            halo_env.ENVIRONMENT_TYPE, {**RECIPE["environment_kwargs"], "max_turns": RECIPE["max_turns"]}
        )
        settled = {}
        for disposition in ("dismiss", "request_analyst_review"):
            episode = self._reset(case)
            for index, (tool, arguments) in enumerate(case["reference"]["recommended_tools"]):
                self.environment.step([episode], [""], [{"tool_calls": [_tool_call(index, tool, arguments)]}])
            cited = case["reference"]["sufficient_evidence_sets"][0]
            self.environment.step([episode], [_final_reply(case, cited, disposition)], [{}])
            settled[disposition] = self.environment.get_trajectories([episode])[0]
        dismissed, reviewed = settled["dismiss"], settled["request_analyst_review"]
        details = [t.info["reward_details"]["triage"] for t in (dismissed, reviewed)]
        self.assertEqual(details[0], {**details[1], "disposition": "dismiss", "strict_pass": True})
        self.assertEqual(details[0]["case_id"], case["id"])
        self.assertTrue(details[1]["citation_valid"] and details[1]["sufficient_evidence"])
        penalties = [
            {name: value for name, value in t.info["reward_components"].items() if name != "reward/objective"}
            for t in (dismissed, reviewed)
        ]
        self.assertEqual(penalties[0], penalties[1])
        self.assertEqual((dismissed.total_reward, reviewed.total_reward), (1.0, 0.0))
        json.dumps(details)

    def test_the_saved_pool_and_a_saved_block_read_back_as_the_pinned_rows(self) -> None:
        rows = [build_env_row(case) for case in POOL]
        block = [row for row in rows if row["id"] in SANITY_BLOCKS["b"]]
        with tempfile.TemporaryDirectory() as scratch:
            for name, train in (("pool", rows), ("block", block), ("reversed", rows[::-1])):
                self.assertTrue(save_split_dataset(Path(scratch, name), train, train[:1]))
            self.assertEqual(verify_pool_dataset(Path(scratch, "pool"))["row_ids"], [row["id"] for row in rows])
            self.assertEqual(len(verify_pool_dataset(Path(scratch, "block"))["row_ids"]), 6)
            with self.assertRaises(ValueError):
                verify_pool_dataset(Path(scratch, "reversed"))


if __name__ == "__main__":
    unittest.main()

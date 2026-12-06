"""Halo environment ``alert_triage``: multi-turn sign-in triage over a private per-episode telemetry snapshot.

Importing this module registers the environment, so a launcher imports it before Halo's environmental GRPO entry
script reads ``environment_type: alert_triage``.
"""

from __future__ import annotations

import json
from typing import Any

from grader import grade_triage_episode, rollout_objective
from tools import DEFAULT_MAX_CALLS, TOOL_SCHEMAS, TRIAGE_SYSTEM_PROMPT, ReplaySession

from halo.environments.episodes.episode_keys import ANSWER_KEY, COMPLETED_KEY, REWARD_DETAILS_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.accounting import initial_tool_counters
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolBudgetExhausted, ToolParameter

ENVIRONMENT_TYPE = "alert_triage"


class AlertTriageEnvironment(NativeToolUseEnvironment):
    """Each episode replays one alert: the five read-only tools answer from the row's snapshot, ``max_tool_calls``
    caps the lookups across all tools, and the final reply is graded against the evidence the episode retrieved.
    """

    requires_answer = True
    SHAPING_COMPONENTS = ("triage_shaping",)

    def __init__(
        self,
        max_tool_calls: int = DEFAULT_MAX_CALLS,
        max_turns: int | None = None,
        credit_unsupported_dismissal: bool = True,
        **kwargs: Any,
    ):
        self.max_tool_calls = max_tool_calls
        self.credit_unsupported_dismissal = credit_unsupported_dismissal
        kwargs.setdefault("system_prompt", TRIAGE_SYSTEM_PROMPT)
        kwargs.setdefault("max_tool_calls_per_turn", 1)
        # Two turns past the budget: one whose call is refused, and the final reply after it.
        super().__init__(
            tool_registry=self._build_registry(),
            max_turns=max_tool_calls + 2 if max_turns is None else max_turns,
            **kwargs,
        )

    def _build_registry(self) -> NativeToolRegistry:
        registry = NativeToolRegistry()
        for schema in TOOL_SCHEMAS:
            function = schema["function"]
            declared = function["parameters"]
            registry.register(
                NativeTool(
                    name=function["name"],
                    description=function["description"],
                    parameters=[
                        ToolParameter(
                            name=name,
                            type=spec["type"],
                            description=spec["description"],
                            required=name in declared["required"],
                        )
                        for name, spec in declared["properties"].items()
                    ],
                    handler=lambda _tool=function["name"], **arguments: self._call_tool(_tool, arguments),
                )
            )
        return registry

    def _call_tool(self, tool: str, arguments: dict[str, Any]) -> str:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise RuntimeError(f"{tool} was called outside an episode, so there is no snapshot to read")
        session: ReplaySession = trajectory.info["replay_session"]
        if len(session.call_history) >= session.max_calls:
            session.invalid_calls += 1
            raise ToolBudgetExhausted(
                f"The budget of {session.max_calls} tool calls is spent. Give your final JSON disposition."
            )
        return session.call_tool(tool, arguments)

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        answer = (context or {}).get(ANSWER_KEY)
        case = json.loads(answer) if isinstance(answer, str) else answer
        if not isinstance(case, dict) or not {"alert", "telemetry", "reference"} <= set(case):
            raise ValueError(
                f"{ENVIRONMENT_TYPE} needs the row's {ANSWER_KEY!r} column to hold the case JSON written by "
                f"build_triage_data.py (alert, telemetry, reference); got {type(answer).__name__}"
            )
        snapshot = {"alert": case["alert"], "telemetry": case["telemetry"]}
        extra = {
            **initial_tool_counters(self.tool_budgets),
            "replay_session": ReplaySession(snapshot, max_calls=self.max_tool_calls),
            "triage_case": case,
            "slices": {"variant": str(case.get("variant", "unknown"))},
        }
        return self._init_trajectory(prompt, context, system_prompt=self.system_prompt, extra_info=extra)

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        case = trajectory.info["triage_case"]
        session: ReplaySession = trajectory.info["replay_session"]
        completed = bool(trajectory.info.get(COMPLETED_KEY))
        grade = grade_triage_episode(
            case_id=str(case.get("id", "unknown")),
            scenario_family=str(case.get("scenario_family", "unknown")),
            reference=case["reference"],
            final_response=str(trajectory.info.get("final_response") or ""),
            retrieved_evidence_ids=session.retrieved_evidence_ids,
            tool_calls=len(session.call_history),
            duplicate_calls=session.duplicate_calls,
            invalid_calls=session.invalid_calls,
            truncated=not completed,
        )
        trajectory.info["triage_grade"] = grade
        objective = rollout_objective(grade, credit_unsupported_dismissal=self.credit_unsupported_dismissal)
        # Saved with each rollout's completion, so two replies to one alert can be compared term by term.
        trajectory.info.setdefault(REWARD_DETAILS_KEY, {})["triage"] = {
            "case_id": grade.case_id,
            "variant": str(case.get("variant", "unknown")),
            "disposition": grade.pred_disposition,
            "citation_valid": grade.citation_valid,
            "sufficient_evidence": grade.sufficient_evidence,
            "invented_citations": grade.invented_citations,
            "tool_calls": grade.tool_calls,
            "duplicate_calls": grade.duplicate_calls,
            "invalid_calls": session.invalid_calls,
            "truncated": grade.truncated,
            "strict_pass": grade.passed,
            "graded_objective": grade.objective,
        }
        return EpisodeGrade(objective=objective, shaping={"triage_shaping": grade.shaping})

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        grade = trajectory.info.get("triage_grade")
        if grade is not None:
            retrieved = trajectory.info["replay_session"].retrieved_evidence_ids
            deciding_sets = trajectory.info["triage_case"]["reference"]["sufficient_evidence_sets"]
            metrics.update(
                {
                    # Retrieval apart from citation: ``sufficient_evidence`` below is what the reply cited.
                    "outcome/retrieved_sufficient": float(any(set(ids) <= retrieved for ids in deciding_sets)),
                    "outcome/strict_pass": float(grade.passed),
                    "outcome/disposition_correct": float(grade.disposition_correct),
                    "outcome/citation_valid": float(grade.citation_valid),
                    "outcome/sufficient_evidence": float(grade.sufficient_evidence),
                    "outcome/false_dismissal": float(grade.false_dismissal),
                    "outcome/false_escalation": float(grade.false_escalation),
                    "outcome/counts_as_workload": float(grade.counts_as_workload),
                    "episode/duplicate_calls": float(grade.duplicate_calls),
                }
            )
        return metrics


register_environment(ENVIRONMENT_TYPE, lambda config: AlertTriageEnvironment(**config), override=True)

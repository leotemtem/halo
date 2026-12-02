"""Halo 1.3.0 custom environment (`AlertTriageEnvironment`) for multi-turn defensive triage RL.

Subclasses `NativeToolUseEnvironment`, registers the 5 read-only replay tools via
`NativeToolRegistry`, binds each episode's telemetry snapshot cleanly via Halo's
per-episode contextvar, grades episodes privately with `grade_triage_episode`, and
exports rich SOC triage metrics (`rollout_metrics`).

Import this module in a launcher wrapper to register `environment_type: alert_triage`
before calling `scripts/training/grpo/environmental.py`.
"""

from __future__ import annotations

import json
from typing import Any

from grader import grade_triage_episode
from tools import TRIAGE_SYSTEM_PROMPT, ReplaySession

try:
    from halo.environments.episodes.episode_scoring import EpisodeGrade
    from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
    from halo.environments.registry import register_environment
    from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

    HALO_AVAILABLE = True
except Exception:
    HALO_AVAILABLE = False


if HALO_AVAILABLE:

    class AlertTriageEnvironment(NativeToolUseEnvironment):
        """Multi-turn defensive alert triage environment backed by private replay snapshots."""

        DEFAULT_MAX_TURNS = 7
        requires_answer = True
        SHAPING_COMPONENTS = ("tool_shaping", "triage_shaping")

        def __init__(self, max_tool_calls: int = 6, **kwargs: Any):
            self.max_tool_calls = max_tool_calls
            registry = self._build_registry()
            super().__init__(
                tool_registry=registry,
                system_prompt=kwargs.pop("system_prompt", TRIAGE_SYSTEM_PROMPT),
                max_tool_calls_per_turn=kwargs.pop("max_tool_calls_per_turn", 2),
                **kwargs,
            )

        def _current_session(self) -> ReplaySession:
            traj = self._active_trajectory()
            session = traj.info.get("replay_session")
            if not isinstance(session, ReplaySession):
                raise RuntimeError("AlertTriageEnvironment missing replay_session on active trajectory")
            return session

        def _build_registry(self) -> NativeToolRegistry:
            reg = NativeToolRegistry()
            reg.register(
                NativeTool(
                    name="get_signin_history",
                    description="Retrieve recent cloud sign-in events for a user.",
                    parameters=[
                        ToolParameter(name="user_id", type="string", description="User identifier."),
                        ToolParameter(name="window_hours", type="integer", description="Lookback window in hours.", required=False),
                    ],
                    handler=lambda user_id, window_hours=24: self._current_session().call_tool(
                        "get_signin_history", {"user_id": user_id, "window_hours": window_hours}
                    ),
                )
            )
            reg.register(
                NativeTool(
                    name="get_device_record",
                    description="Retrieve MDM/endpoint inventory record for a device_id.",
                    parameters=[
                        ToolParameter(name="device_id", type="string", description="Device identifier."),
                    ],
                    handler=lambda device_id: self._current_session().call_tool(
                        "get_device_record", {"device_id": device_id}
                    ),
                )
            )
            reg.register(
                NativeTool(
                    name="get_approved_changes",
                    description="Retrieve travel approvals and IT change tickets for a user.",
                    parameters=[
                        ToolParameter(name="user_id", type="string", description="User identifier."),
                    ],
                    handler=lambda user_id: self._current_session().call_tool(
                        "get_approved_changes", {"user_id": user_id}
                    ),
                )
            )
            reg.register(
                NativeTool(
                    name="get_ip_reputation",
                    description="Retrieve ASN classification and threat intelligence for an IP address.",
                    parameters=[
                        ToolParameter(name="ip_address", type="string", description="IPv4 or IPv6 address."),
                    ],
                    handler=lambda ip_address: self._current_session().call_tool(
                        "get_ip_reputation", {"ip_address": ip_address}
                    ),
                )
            )
            reg.register(
                NativeTool(
                    name="get_mfa_events",
                    description="Retrieve recent MFA events and pipeline health for a user.",
                    parameters=[
                        ToolParameter(name="user_id", type="string", description="User identifier."),
                        ToolParameter(name="window_hours", type="integer", description="Lookback window in hours.", required=False),
                    ],
                    handler=lambda user_id, window_hours=24: self._current_session().call_tool(
                        "get_mfa_events", {"user_id": user_id, "window_hours": window_hours}
                    ),
                )
            )
            return reg

        def _reset_single(self, prompt: Any, context: dict[str, Any] | None = None):
            ctx = dict(context or {})
            raw_answer = ctx.get("answer")
            answer_obj = json.loads(raw_answer) if isinstance(raw_answer, str) else dict(raw_answer or {})
            snapshot = {"telemetry": answer_obj.get("telemetry", {})}
            session = ReplaySession(snapshot=snapshot, max_calls=self.max_tool_calls)
            extra = {
                "replay_session": session,
                "triage_reference": answer_obj.get("reference", {}),
                "triage_case_id": answer_obj.get("id", "unknown"),
                "triage_family": answer_obj.get("scenario_family", "unknown"),
                "slices": {"scenario_family": str(answer_obj.get("scenario_family", "unknown"))},
            }
            return self._init_trajectory(prompt, ctx, system_prompt=self.system_prompt, extra_info=extra)

        def _episode_shaping(self, trajectory: Any) -> dict[str, float]:
            base = super()._episode_shaping(trajectory)
            grade = trajectory.info.get("triage_grade")
            base["triage_shaping"] = float(grade.shaping) if grade is not None else 0.0
            return base

        def _grade_episode(self, trajectory: Any, context: dict[str, Any] | None = None) -> EpisodeGrade:
            session: ReplaySession = trajectory.info["replay_session"]
            reference: dict[str, Any] = trajectory.info["triage_reference"]
            final_text = str(trajectory.info.get("final_response") or "")
            completed = bool(trajectory.info.get("completed"))

            grade = grade_triage_episode(
                case_id=str(trajectory.info.get("triage_case_id", "unknown")),
                scenario_family=str(trajectory.info.get("triage_family", "unknown")),
                reference=reference,
                final_response=final_text,
                retrieved_evidence_ids=session.retrieved_evidence_ids,
                tool_calls=len(session.call_history),
                duplicate_calls=session.duplicate_calls,
                invalid_calls=session.invalid_calls,
                truncated=not completed,
            )
            trajectory.info["triage_grade"] = grade
            return EpisodeGrade(objective=grade.objective)

        def rollout_metrics(self, trajectory: Any) -> dict[str, float]:
            metrics = super().rollout_metrics(trajectory)
            grade = trajectory.info.get("triage_grade")
            if grade is not None:
                metrics.update(
                    {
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

    def register_triage_environment() -> None:
        register_environment("alert_triage", lambda env_config: AlertTriageEnvironment(**env_config))

    register_triage_environment()

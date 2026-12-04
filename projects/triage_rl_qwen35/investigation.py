"""Replays investigations of one case through the evaluation tools: which calls are possible from what the analyst
knows, what each ordering retrieves, and the shortest ordering that decides the alert.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from itertools import permutations
from typing import Any

from runbook import SOURCES, Assessment, assess_source, decide, find_alert_signin
from tools import TRIAGE_SYSTEM_PROMPT, ReplaySession

TOOL_BY_SOURCE = {
    "signin_history": "get_signin_history",
    "device_record": "get_device_record",
    "approved_changes": "get_approved_changes",
    "ip_reputation": "get_ip_reputation",
    "mfa_events": "get_mfa_events",
}


def snapshot_of(case: dict[str, Any]) -> dict[str, Any]:
    return {"alert": case["alert"], "telemetry": case["telemetry"]}


def reference_investigation_messages(
    case: dict[str, Any],
    session: ReplaySession,
    *,
    serialize_arguments: bool = False,
    calls: list[tuple[str, dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Replay ``calls`` (default: the reference investigation) and return the conversation before the final reply."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": TRIAGE_SYSTEM_PROMPT},
        {"role": "user", "content": case["prompt"]},
    ]
    for step, (tool, arguments) in enumerate(calls or case["reference"]["recommended_tools"], start=1):
        call_id = f"call_{step}"
        call = {
            "id": call_id,
            "type": "function",
            "function": {"name": tool, "arguments": json.dumps(arguments) if serialize_arguments else arguments},
        }
        messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        messages.append(
            {"role": "tool", "tool_call_id": call_id, "name": tool, "content": session.call_tool(tool, arguments)}
        )
    return messages


def call_arguments(source: str, alert: dict[str, Any], device_id: str | None) -> dict[str, Any] | None:
    """Arguments for ``source`` from identifiers the analyst holds, or ``None`` while the device id is unknown."""
    if source == "device_record":
        return {"device_id": device_id} if device_id else None
    if source == "ip_reputation":
        return {"ip_address": alert["source_ip"]}
    return {"user_id": alert["user_id"]}


def replay(
    case: dict[str, Any], order: tuple[str, ...], max_calls: int
) -> tuple[list, dict[str, Assessment], set[str]]:
    """Runs ``order`` through a fresh session. Returns the calls made, each retrieved source's reading and the
    evidence ids retrieved; a device lookup before the device id is known, and any call past the budget, is skipped.
    """
    alert = case["alert"]
    session = ReplaySession(snapshot_of(case), max_calls=max_calls)
    device_id = alert["device_id"]
    calls, assessments = [], {}
    for source in order:
        arguments = call_arguments(source, alert, device_id)
        if arguments is None or len(calls) == max_calls:
            continue
        payload = json.loads(session.call_tool(TOOL_BY_SOURCE[source], arguments))
        calls.append((TOOL_BY_SOURCE[source], arguments))
        assessments[source] = assess_source(source, payload, alert)
        if source == "signin_history" and device_id is None:
            current = find_alert_signin(payload, alert)
            device_id = current["device_id"] if current else None
    return calls, assessments, set(session.retrieved_evidence_ids)


def orderings(max_calls: int) -> Iterator[tuple[str, ...]]:
    for length in range(1, max_calls + 1):
        yield from permutations(SOURCES, length)


def shortest_deciding_path(case: dict[str, Any], max_calls: int) -> list[tuple[str, dict[str, Any]]] | None:
    """The fewest calls whose retrieved records support the reference disposition, signal sources tried first."""
    reference = case["reference"]["disposition"]
    flagged = [s for s in SOURCES if s in case["signal_sources"]]
    preferred = sorted(orderings(max_calls), key=lambda order: (len(order), [s not in flagged for s in order]))
    for order in preferred:
        calls, assessments, _ = replay(case, order, max_calls)
        if len(calls) == len(order) and decide(assessments) == reference:
            return calls
    return None


def misleading_orderings(case: dict[str, Any], max_calls: int) -> list[tuple[str, ...]]:
    """Orderings within the budget whose records support a disposition other than the reference."""
    reference = case["reference"]["disposition"]
    wrong = []
    for order in orderings(max_calls):
        _, assessments, _ = replay(case, order, max_calls)
        if decide(assessments) not in (None, reference):
            wrong.append(order)
    return wrong


def recovery_orderings(case: dict[str, Any], max_calls: int) -> list[tuple[str, ...]]:
    """Source orderings of an analyst who cannot tell which signal sources will decide: the signal sources in some
    order (the sign-in history first where the device id comes from it), stopping at the first call that decides.
    Only orderings longer than the shortest deciding path are returned: each spends a call on a record that
    settles nothing and goes on to the next source.
    """
    reference = case["reference"]["disposition"]
    flagged = [s for s in SOURCES if s in case["signal_sources"]]
    lead = ("signin_history",) if case["alert"]["device_id"] is None and "signin_history" not in flagged else ()
    shortest = len(case["reference"]["recommended_tools"])
    found = []
    for tail in permutations(flagged):
        order = (*lead, *tail)
        for length in range(1, len(order) + 1):
            calls, assessments, _ = replay(case, order[:length], max_calls)
            if len(calls) < length:
                break
            if decide(assessments) == reference:
                if length > shortest and order[:length] not in found:
                    found.append(order[:length])
                break
    return found

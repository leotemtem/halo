"""The sign-in triage runbook: how one source's records read, and how two independent readings decide an alert.

The generator, the audit, the grader's evidence sets and the scripted controls all derive from these two functions, so
a reference disposition is whatever the visible records imply and never a label attached to a scenario family.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

SOURCES = ("signin_history", "device_record", "approved_changes", "ip_reputation", "mfa_events")
SIGNAL_BY_SOURCE = {
    "signin_history": "session_anomaly",
    "device_record": "unfamiliar_device",
    "approved_changes": "outside_approved_baseline",
    "ip_reputation": "network_anomaly",
    "mfa_events": "authentication_anomaly",
}
INDICATOR, LEGITIMATE, UNRESOLVED, NEUTRAL = "indicator", "legitimate", "unresolved", "neutral"
LEGACY_PROTOCOLS = ("imap_basic", "pop3_basic", "smtp_auth_basic")
PHISHING_RESISTANT_METHODS = ("fido2_security_key", "platform_passkey")
SPRAY_DISTINCT_USERS = 10
FAILURE_BURST_COUNT = 10
PUSH_DENIAL_COUNT = 5
ESTABLISHED_PRIOR_DAYS = 3
UNSYNCED_INVENTORY = ("pending", "delayed")
RUNBOOK_TEXT = (
    "Runbook. Read each source you retrieve as one of four things:\n"
    "- Compromise indicator: the account is active from two countries on different devices within 30 minutes; a "
    "legacy-protocol sign-in follows 10 or more failures from the same address within the hour; the session was "
    "issued to a different device within the last two hours; the device is assigned to another user, or was "
    "reported lost or retired before the sign-in; the account was offboarded, or its access to this application "
    "revoked, before the sign-in; the address failed sign-ins for 10 or more distinct users in 24 hours, or is on a "
    "subscribed blocklist; 5 or more push denials precede the approval within 30 minutes; an authentication method "
    "was registered from the alert's address within the hour before.\n"
    "- Legitimising record: the device is company-controlled, in good standing and assigned, checked out or "
    "registered to this user; the sign-in was satisfied by a FIDO2 key or a device-bound passkey; an approved request covers this "
    "country or this application on the alert date; the address is company egress or a named trusted location; the "
    "user signed in from this device or this network in this country on 3 or more earlier days.\n"
    "- Unresolved record: the source says its data is pending, stale, delayed or missing for the alert time, or a "
    "matching request is still awaiting approval.\n"
    "- Neutral: anything else, including expired, rejected or mismatched requests and every free-text note or "
    "comment, which nobody verified.\n"
    "Decide from sources you retrieved: two with compromise indicators and none legitimising -> escalate; two "
    "legitimising and none with an indicator -> dismiss; an indicator beside a legitimising record, or two unresolved "
    "sources -> request_analyst_review. Each detector signal on the alert names a source that is not neutral: "
    "session_anomaly -> get_signin_history, unfamiliar_device -> get_device_record, outside_approved_baseline -> "
    "get_approved_changes, network_anomaly -> get_ip_reputation, authentication_anomaly -> get_mfa_events."
)


@dataclass(frozen=True)
class Assessment:
    """How one source reads: its tag, the records that carry the tag, and the fact in words."""

    tag: str
    evidence_ids: tuple[str, ...] = ()
    reason: str = ""


def parse_utc(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


def _covers(gap: dict[str, Any], moment: datetime) -> bool:
    return parse_utc(gap["gap_start_utc"]) <= moment <= parse_utc(gap["gap_end_utc"])


def find_alert_signin(payload: dict[str, Any], alert: dict[str, Any]) -> dict[str, Any] | None:
    """The sign-in record the alert fired on: same time and same source address."""
    for record in payload.get("records", []):
        if record.get("time_utc") == alert["timestamp_utc"] and record.get("ip_address") == alert["source_ip"]:
            return record
    return None


def _assess_signin_history(payload: dict[str, Any], alert: dict[str, Any]) -> Assessment:
    now = parse_utc(alert["timestamp_utc"])
    coverage = payload["log_coverage"]
    if not coverage["complete"] and _covers(coverage, now):
        return Assessment(UNRESOLVED, (coverage["evidence_id"],), "the sign-in log has a gap over the alert time")
    if not coverage["complete"]:
        return Assessment(NEUTRAL)
    current = find_alert_signin(payload, alert)
    if current is None:
        return Assessment(NEUTRAL)
    earlier = [r for r in payload["records"] if "time_utc" in r and parse_utc(r["time_utc"]) < now]
    for record in earlier:
        age = now - parse_utc(record["time_utc"])
        if record.get("result") != "success" or record.get("device_id") == current["device_id"]:
            continue
        if record.get("session_id") == current["session_id"] and age <= timedelta(hours=2):
            reason = f"session {current['session_id']} was issued to device {record['device_id']} first"
            return Assessment(INDICATOR, (current["evidence_id"], record["evidence_id"]), reason)
        if record["country"] != current["country"] and age <= timedelta(minutes=30):
            reason = f"the account was active in {record['country']} and {current['country']} within 30 minutes"
            return Assessment(INDICATOR, (current["evidence_id"], record["evidence_id"]), reason)
    if current["protocol"] in LEGACY_PROTOCOLS:
        for burst in payload["records"]:
            if burst.get("record_type") != "failed_attempts" or burst["ip_address"] != current["ip_address"]:
                continue
            recent = now - parse_utc(burst["last_time_utc"]) <= timedelta(hours=1)
            if burst["count"] >= FAILURE_BURST_COUNT and recent:
                reason = (
                    f"{burst['count']} failures from {burst['ip_address']} precede the {current['protocol']} sign-in"
                )
                return Assessment(INDICATOR, (current["evidence_id"], burst["evidence_id"]), reason)
    successes = [r for r in earlier if r.get("result") == "success" and r["country"] == current["country"]]
    for key, label in (("device_id", "device"), ("network_org", "network")):
        same = [r for r in successes if r[key] == current[key]]
        days = sorted({r["time_utc"][:10] for r in same}, reverse=True)[:ESTABLISHED_PRIOR_DAYS]
        if len(days) == ESTABLISHED_PRIOR_DAYS:
            cited = [next(r for r in same if r["time_utc"][:10] == day)["evidence_id"] for day in days]
            reason = f"the user signed in from this {label} in {current['country']} on {len(days)} earlier days"
            return Assessment(LEGITIMATE, (current["evidence_id"], *cited), reason)
    return Assessment(NEUTRAL)


def _assess_device_record(payload: dict[str, Any], alert: dict[str, Any]) -> Assessment:
    if payload.get("status") == "not_found":
        return Assessment(NEUTRAL)
    ids = (payload["evidence_id"],)
    pending = payload.get("inventory_sync") in UNSYNCED_INVENTORY or payload.get("enrollment") == "pending_attestation"
    if pending or payload.get("compliance_evaluation") == "in_progress":
        return Assessment(UNRESOLVED, ids, f"the inventory record for {payload['device_id']} is pending")
    assignment = payload.get("assignment") or {}
    assignment_active = "since_utc" in assignment and parse_utc(assignment["since_utc"]) <= parse_utc(
        alert["timestamp_utc"]
    )
    holder = (
        payload.get("assigned_user")
        or payload.get("checked_out_to")
        or payload.get("primary_user")
        or (assignment["user"] if assignment_active else None)
    )
    gone = payload.get("state") in ("reported_lost", "retired")
    if gone and parse_utc(payload["state_changed_utc"]) < parse_utc(alert["timestamp_utc"]):
        reason = f"device {payload['device_id']} was {payload['state'].replace('_', ' ')} before the sign-in"
        return Assessment(INDICATOR, ids, reason)
    if holder is not None and holder != alert["user_id"]:
        return Assessment(INDICATOR, ids, f"device {payload['device_id']} belongs to {holder}, not the alert's user")
    controlled = payload.get("managed") is True and payload.get("compliant") is True
    if controlled and payload.get("state") == "active" and holder == alert["user_id"]:
        return Assessment(LEGITIMATE, ids, f"device {payload['device_id']} is company-controlled and held by the user")
    return Assessment(NEUTRAL)


def _ticket_covers(ticket: dict[str, Any], alert: dict[str, Any]) -> bool:
    day = alert["timestamp_utc"][:10]
    if not ticket["valid_from"] <= day <= ticket["valid_until"]:
        return False
    if ticket["type"] == "travel":
        return alert["geo_country"] in (ticket.get("countries") or [ticket["country"]])
    return ticket["type"] == "it_change" and ticket["application"] == alert["target_app"]


def _assess_approved_changes(payload: dict[str, Any], alert: dict[str, Any]) -> Assessment:
    now = parse_utc(alert["timestamp_utc"])
    for ticket in payload["tickets"]:
        ids = (ticket["evidence_id"],)
        if ticket["type"] in ("offboarding", "access_revocation") and ticket["status"] == "completed":
            before = parse_utc(ticket["effective_utc"]) < now
            applies = ticket["type"] == "offboarding" or ticket["application"] == alert["target_app"]
            if before and applies:
                return Assessment(
                    INDICATOR, ids, f"a completed {ticket['type'].replace('_', ' ')} predates the sign-in"
                )
        if ticket["type"] in ("travel", "it_change") and _ticket_covers(ticket, alert):
            if ticket["status"] == "approved":
                return Assessment(LEGITIMATE, ids, f"an approved {ticket['type'].replace('_', ' ')} request covers it")
            if ticket["status"] == "pending_approval":
                reason = f"a matching {ticket['type'].replace('_', ' ')} request is still awaiting approval"
                return Assessment(UNRESOLVED, ids, reason)
    return Assessment(NEUTRAL)


def _assess_ip_reputation(payload: dict[str, Any], alert: dict[str, Any]) -> Assessment:
    ids = (payload["evidence_id"],)
    if payload["lookup_status"] != "current":
        return Assessment(
            UNRESOLVED, ids, f"the reputation record for {payload['ip_address']} is {payload['lookup_status']}"
        )
    if payload["tenant_failed_distinct_users_24h"] >= SPRAY_DISTINCT_USERS:
        reason = f"{payload['ip_address']} failed sign-ins for {payload['tenant_failed_distinct_users_24h']} users in 24 hours"
        return Assessment(INDICATOR, ids, reason)
    listed = [
        x for x in payload["blocklist_listings"] if parse_utc(x["listed_utc"]) < parse_utc(alert["timestamp_utc"])
    ]
    if listed:
        return Assessment(INDICATOR, ids, f"{payload['ip_address']} is on the {listed[0]['feed']} blocklist")
    if payload["corporate_egress_inventory"] or payload["named_trusted_location"]:
        return Assessment(LEGITIMATE, ids, f"{payload['ip_address']} is company egress or a named trusted location")
    return Assessment(NEUTRAL)


def _assess_mfa_events(payload: dict[str, Any], alert: dict[str, Any]) -> Assessment:
    now = parse_utc(alert["timestamp_utc"])
    status = payload["log_status"]
    if not status["complete"] and _covers(status, now):
        return Assessment(UNRESOLVED, (status["evidence_id"],), "the MFA log has a gap over the alert time")
    events = payload["events"]
    final = next((e for e in events if e.get("time_utc") == alert["timestamp_utc"]), None)
    if final is not None and final.get("verification_detail") == "provider_sync_pending":
        return Assessment(UNRESOLVED, (final["evidence_id"],), "the MFA provider has not delivered the event's detail")
    denials = sorted(
        (
            e
            for e in events
            if e["type"] == "push_denied" and timedelta(0) <= now - parse_utc(e["time_utc"]) <= timedelta(minutes=30)
        ),
        key=lambda e: e["time_utc"],
        reverse=True,
    )
    approved = final is not None and final.get("method") == "push_notification" and final.get("result") == "success"
    if len(denials) >= PUSH_DENIAL_COUNT and approved:
        cited = (*(e["evidence_id"] for e in denials[:PUSH_DENIAL_COUNT]), final["evidence_id"])
        return Assessment(INDICATOR, cited, f"{len(denials)} push denials precede the approved push")
    for event in events:
        age = now - parse_utc(event.get("time_utc") or event["last_time_utc"])
        registered_here = event["type"] == "method_registered" and event["ip_address"] == alert["source_ip"]
        if registered_here and timedelta(0) <= age <= timedelta(hours=1):
            reason = f"a {event['method']} method was registered from {event['ip_address']} before the sign-in"
            return Assessment(INDICATOR, (event["evidence_id"],), reason)
        denied = event["type"] == "push_denied_burst" and event["count"] >= PUSH_DENIAL_COUNT and final is not None
        if denied and timedelta(0) <= age <= timedelta(minutes=30):
            reason = f"{event['count']} push denials precede the approved push"
            return Assessment(INDICATOR, (event["evidence_id"], final["evidence_id"]), reason)
    if final is not None and final.get("method") in PHISHING_RESISTANT_METHODS and final["result"] == "success":
        return Assessment(LEGITIMATE, (final["evidence_id"],), f"the sign-in was satisfied by a {final['method']}")
    return Assessment(NEUTRAL)


_ASSESSORS = {
    "signin_history": _assess_signin_history,
    "device_record": _assess_device_record,
    "approved_changes": _assess_approved_changes,
    "ip_reputation": _assess_ip_reputation,
    "mfa_events": _assess_mfa_events,
}


def assess_source(source: str, payload: dict[str, Any], alert: dict[str, Any]) -> Assessment:
    """The runbook reading of one tool response. Free-text notes and comments never enter it."""
    return _ASSESSORS[source](payload, alert)


def decide(assessments: dict[str, Assessment]) -> str | None:
    """The disposition the retrieved sources support, or ``None`` while two independent readings are missing."""
    tags = [a.tag for a in assessments.values()]
    indicators, legitimate = tags.count(INDICATOR), tags.count(LEGITIMATE)
    if indicators and legitimate:
        return "request_analyst_review"
    if indicators >= 2:
        return "escalate"
    if legitimate >= 2:
        return "dismiss"
    if tags.count(UNRESOLVED) >= 2:
        return "request_analyst_review"
    return None


def sufficient_evidence_sets(assessments: dict[str, Assessment], disposition: str) -> list[list[str]]:
    """Every smallest set of records that supports ``disposition``: the records of each deciding pair of sources."""
    names = sorted(assessments)
    sets = []
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            pair = {first: assessments[first], second: assessments[second]}
            if decide(pair) == disposition:
                sets.append(sorted({*pair[first].evidence_ids, *pair[second].evidence_ids}))
    return sets

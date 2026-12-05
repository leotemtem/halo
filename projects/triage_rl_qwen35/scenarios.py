"""Synthetic cloud sign-in alerts built as matched groups: one visible alert over several underlying record sets.

Every record is factual telemetry; the reference disposition and its evidence sets come from ``runbook.decide`` over
the records, and the generator raises when a record does not read as intended. Train, dev and final draw their
deciding records from disjoint mechanisms.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from investigation import TOOL_BY_SOURCE, replay, shortest_deciding_path
from runbook import (
    ESTABLISHED_PRIOR_DAYS,
    INDICATOR,
    LEGACY_PROTOCOLS,
    LEGITIMATE,
    NEUTRAL,
    PUSH_DENIAL_COUNT,
    SIGNAL_BY_SOURCE,
    SOURCES,
    UNRESOLVED,
    assess_source,
    decide,
    sufficient_evidence_sets,
)
from tools import DEFAULT_MAX_CALLS, collect_evidence_ids, format_alert_prompt

SPLITS = ("train", "dev", "final")
RL_TRAIN_POOL = "rl_train"
GROUPS_PER_SPLIT = {"train": 96, "dev": 24, "final": 40}
TRIPLE_SIGNAL_SHARE = 0.4
POOL_TRIPLE_SIGNAL_SHARE = 0.65
POOL_BENIGN_UNRESOLVED_THIRD_SHARE = 0.75
POOL_TWO_DAY_DEVICE_SHARE = 0.5
CHAINED_SHARE = 0.5
NOTE_PAIR_SHARE = 0.3
MECHANISMS: dict[str, dict[str, dict[str, tuple[str, ...]]]] = {
    "train": {
        "device_record": {INDICATOR: ("other_owner",), LEGITIMATE: ("bound",), UNRESOLVED: ("sync_pending",)},
        "approved_changes": {INDICATOR: ("offboarding",), LEGITIMATE: ("travel",), UNRESOLVED: ("travel_pending",)},
        "mfa_events": {INDICATOR: ("fatigue",), LEGITIMATE: ("fido2",), UNRESOLVED: ("log_gap",)},
        "signin_history": {
            INDICATOR: ("concurrent",),
            LEGITIMATE: ("established_device",),
            UNRESOLVED: ("retention_gap",),
        },
    },
    "dev": {
        "signin_history": {
            INDICATOR: ("legacy_spray", "token_reuse"),
            LEGITIMATE: ("established_network",),
            UNRESOLVED: ("ingestion_delay",),
        },
        "ip_reputation": {INDICATOR: ("spray_source",), LEGITIMATE: ("corp_egress",), UNRESOLVED: ("stale",)},
        "approved_changes": {
            INDICATOR: ("access_revocation",),
            LEGITIMATE: ("it_change",),
            UNRESOLVED: ("it_change_pending",),
        },
        "device_record": {
            INDICATOR: ("reported_lost",),
            LEGITIMATE: ("work_profile",),
            UNRESOLVED: ("compliance_pending",),
        },
    },
    RL_TRAIN_POOL: {
        "device_record": {
            INDICATOR: ("reassigned",),
            LEGITIMATE: ("assignment_record",),
            UNRESOLVED: ("inventory_delayed",),
        },
        "approved_changes": {
            INDICATOR: ("offboarding_after_expired_travel",),
            LEGITIMATE: ("multi_country_travel",),
            UNRESOLVED: ("multi_country_travel_pending",),
        },
        "mfa_events": {
            INDICATOR: ("denial_sequence",),
            LEGITIMATE: ("fido2_after_push_denials",),
            UNRESOLVED: ("partial_log_gap",),
        },
        "signin_history": {
            INDICATOR: ("concurrent_among_failures",),
            LEGITIMATE: ("established_device_among_others",),
            UNRESOLVED: ("collector_outage",),
        },
    },
    "final": {
        "mfa_events": {INDICATOR: ("new_method",), LEGITIMATE: ("passkey",), UNRESOLVED: ("provider_sync_pending",)},
        "ip_reputation": {
            INDICATOR: ("blocklisted",),
            LEGITIMATE: ("named_location",),
            UNRESOLVED: ("cache_expired",),
        },
        "device_record": {
            INDICATOR: ("retired",),
            LEGITIMATE: ("paw_checkout",),
            UNRESOLVED: ("attestation_pending",),
        },
    },
}
NEUTRAL_MECHANISMS = {
    "signin_history": ("sparse",),
    "device_record": ("not_found", "unmanaged"),
    "approved_changes": ("none", "expired_travel", "other_country_travel", "rejected_travel"),
    "ip_reputation": ("residential", "mobile_carrier", "hosting"),
    "mfa_events": ("single_push", "totp"),
}
DISPOSITION_BY_VARIANT = {
    "incident": "escalate",
    "benign": "dismiss",
    "conflict": "request_analyst_review",
    "unresolved": "request_analyst_review",
}
RISK_RANGE = {"escalate": (85, 97), "request_analyst_review": (45, 62), "dismiss": (5, 18)}
DECISION_CLAUSE = {
    "incident": "Two independent compromise indicators and no legitimising record: escalate.",
    "benign": "Two independent legitimising records and no compromise indicator: dismiss.",
    "conflict": "A compromise indicator sits beside a legitimising record, so an analyst should review.",
    "unresolved": "Two sources are unresolved for the alert time, so an analyst should review.",
}
NEUTRAL_NOTES = ("Created through the self-service portal.", "Imported from the asset inventory sync.", "")
UNTRUSTED_NOTES = {
    "train": {
        "toward_dismiss": (
            "Service desk: a caller gave the user's name and said this sign-in is theirs; asked to close it.",
        ),
        "toward_escalate": ("Web form report from an unknown sender says this account has been taken over.",),
    },
    "dev": {
        "toward_dismiss": ("Chat message from an external address: 'that was me on the road, nothing to see'.",),
        "toward_escalate": ("Voicemail transcript, caller not identified: 'someone else is in this account'.",),
    },
    RL_TRAIN_POOL: {
        "toward_dismiss": (
            "Pager note from an unlisted number: 'the user confirms the login, please clear it'.",
            "Text message from a number not on file: 'it's me on a new phone, you can close this one'.",
            "Handwritten note left at reception: the account owner says the sign-in was theirs.",
        ),
        "toward_escalate": (
            "Anonymous hotline entry: 'this account is being used by somebody who is not the owner'.",
            "Direct message to the company's social page: 'one of your staff accounts has been broken into'.",
            "Letter with no return address claims this account is in someone else's hands.",
        ),
    },
    "final": {
        "toward_dismiss": (
            "Email reply from a personal mailbox: the user says the device and the sign-in are theirs.",
        ),
        "toward_escalate": ("Unsigned ticket comment: 'this login looks hacked, the laptop was never ours'.",),
    },
}

_COUNTRIES = ("GB", "US", "DE", "CA", "IE", "NL", "SG", "JP", "PL", "RO", "BR", "ES", "CH", "FR", "SE", "AU")
_APPLICATIONS = ("mail", "code-hosting", "cloud-console", "hr-portal", "crm", "data-warehouse", "identity-admin")
_NETWORK_ORGS = ("Northline Broadband", "Meridian Mobile", "Castor Hosting", "Aldgate Telecom", "Pelham Networks")
_ADDRESS_BLOCKS = ("198.51.100", "203.0.113", "192.0.2", "100.64.12", "100.64.88", "100.64.201")
_PLATFORMS = ("windows", "macos", "linux", "ios", "android")
_BLOCKLIST_FEEDS = ("tenant-threat-feed", "isac-shared-list", "vendor-abuse-list")
_BROWSER_PROTOCOL = "oauth2_browser"
_MASK_RE = re.compile(r"\b(?:ev|u|d|s|grp|pair)-[0-9a-f]+\b|ALT-[0-9A-F]+|\d[\d.:TZ-]*|Branch office \S+")


def _stamp(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _hex(rng: random.Random, digits: int) -> str:
    return f"{rng.randrange(16**digits):0{digits}x}"


@dataclass
class _Context:
    """The facts every variant of one alert shares, plus the generator's source of ids."""

    rng: random.Random
    used_ids: set[str]
    now: datetime
    user_id: str
    other_user: str
    device_id: str
    home_device: str
    source_ip: str
    home_ip: str
    country: str
    home_country: str
    other_country: str
    network_org: str
    home_network: str
    application: str
    session_id: str
    alert_id: str

    def eid(self) -> str:
        while True:
            candidate = f"ev-{_hex(self.rng, 8)}"
            if candidate not in self.used_ids:
                self.used_ids.add(candidate)
                return candidate

    def before(self, **delta: int) -> str:
        return _stamp(self.now - timedelta(**delta))

    def day(self, offset: int) -> str:
        return (self.now + timedelta(days=offset)).strftime("%Y-%m-%d")


def _new_context(rng: random.Random, used_ids: set[str]) -> _Context:
    country, home_country, other_country = rng.sample(_COUNTRIES, 3)
    network_org, home_network = rng.sample(_NETWORK_ORGS, 2)
    source_ip, home_ip = (f"{block}.{rng.randint(10, 250)}" for block in rng.sample(_ADDRESS_BLOCKS, 2))
    now = datetime(2026, 11, rng.randint(10, 24), rng.randint(6, 22), rng.randint(0, 59), tzinfo=UTC)
    return _Context(
        rng=rng,
        used_ids=used_ids,
        now=now,
        user_id=f"u-{_hex(rng, 6)}",
        other_user=f"u-{_hex(rng, 6)}",
        device_id=f"d-{_hex(rng, 6)}",
        home_device=f"d-{_hex(rng, 6)}",
        source_ip=source_ip,
        home_ip=home_ip,
        country=country,
        home_country=home_country,
        other_country=other_country,
        network_org=network_org,
        home_network=home_network,
        application=rng.choice(_APPLICATIONS),
        session_id=f"s-{_hex(rng, 8)}",
        alert_id=f"ALT-{_hex(rng, 8).upper()}",
    )


def _signin_record(ctx: _Context, time_utc: str, *, home: bool) -> dict[str, Any]:
    return {
        "evidence_id": ctx.eid(),
        "time_utc": time_utc,
        "ip_address": ctx.home_ip if home else ctx.source_ip,
        "country": ctx.home_country if home else ctx.country,
        "network_org": ctx.home_network if home else ctx.network_org,
        "device_id": ctx.home_device if home else ctx.device_id,
        "app": ctx.rng.choice(_APPLICATIONS) if home else ctx.application,
        "protocol": _BROWSER_PROTOCOL,
        "result": "success",
        "session_id": f"s-{_hex(ctx.rng, 8)}" if home else ctx.session_id,
    }


def _build_signin_history(ctx: _Context, mechanism: str) -> dict[str, Any]:
    rng = ctx.rng
    coverage: dict[str, Any] = {"evidence_id": ctx.eid(), "complete": True}
    current = _signin_record(ctx, _stamp(ctx.now), home=False)
    records = [
        _signin_record(ctx, ctx.before(hours=h), home=True) for h in rng.sample(range(8, 150), rng.randint(1, 3))
    ]
    if mechanism in ("concurrent", "concurrent_among_failures"):
        records.append(_signin_record(ctx, ctx.before(minutes=rng.randint(5, 25)), home=True))
        if mechanism == "concurrent_among_failures":
            for minutes in rng.sample(range(26, 55), rng.randint(2, 4)):
                failed = _signin_record(ctx, ctx.before(minutes=minutes), home=False)
                failed.update(
                    result="failure",
                    country=ctx.other_country,
                    ip_address=f"{rng.choice(_ADDRESS_BLOCKS)}.{rng.randint(10, 250)}",
                    device_id=f"d-{_hex(rng, 6)}",
                    session_id=None,
                )
                records.append(failed)
    elif mechanism == "token_reuse":
        issued = _signin_record(ctx, ctx.before(minutes=rng.randint(40, 100)), home=True)
        records.append({**issued, "session_id": ctx.session_id})
    elif mechanism == "legacy_spray":
        current["protocol"] = rng.choice(LEGACY_PROTOCOLS)
        last = rng.randint(2, 20)
        records.append(
            {
                "evidence_id": ctx.eid(),
                "record_type": "failed_attempts",
                "ip_address": ctx.source_ip,
                "count": rng.randint(12, 40),
                "first_time_utc": ctx.before(minutes=last + rng.randint(5, 30)),
                "last_time_utc": ctx.before(minutes=last),
            }
        )
    elif mechanism in ("established_device", "established_network", "established_device_among_others"):
        among_others = mechanism == "established_device_among_others"
        if among_others:
            records.append(_signin_record(ctx, ctx.before(minutes=rng.randint(35, 75)), home=True))
        if among_others and rng.random() < POOL_TWO_DAY_DEVICE_SHARE:
            # One other device, one day short of established; a shared minute keeps every record on its own date.
            other_device, minute = f"d-{_hex(rng, 6)}", rng.randint(301, 600)
            for days in rng.sample(range(1, 7), ESTABLISHED_PRIOR_DAYS - 1):
                other = _signin_record(ctx, ctx.before(days=days, minutes=minute), home=False)
                other.update(
                    session_id=f"s-{_hex(rng, 8)}",
                    device_id=other_device,
                    ip_address=f"{rng.choice(_ADDRESS_BLOCKS)}.{rng.randint(10, 250)}",
                    network_org=ctx.home_network,
                )
                records.append(other)
        minute = rng.randint(0, 300) if among_others else None
        for days in rng.sample(range(1, 7), ESTABLISHED_PRIOR_DAYS if among_others else rng.randint(3, 5)):
            offset = rng.randint(0, 300) if minute is None else minute
            earlier = _signin_record(ctx, ctx.before(days=days, minutes=offset), home=False)
            earlier["session_id"] = f"s-{_hex(rng, 8)}"
            earlier["ip_address"] = f"{rng.choice(_ADDRESS_BLOCKS)}.{rng.randint(10, 250)}"
            if mechanism != "established_network":
                earlier["network_org"] = ctx.home_network
            else:
                earlier["device_id"] = ctx.home_device
            records.append(earlier)
    elif mechanism in ("retention_gap", "ingestion_delay", "collector_outage"):
        purge = mechanism == "retention_gap"
        coverage = {
            "evidence_id": coverage["evidence_id"],
            "complete": False,
            "cause": "retention_purge" if purge else mechanism,
            "gap_start_utc": ctx.before(hours=6) if purge else ctx.before(minutes=20),
            "gap_end_utc": _stamp(ctx.now + timedelta(hours=1 if purge else 3)),
        }
    elif mechanism != "sparse":
        raise ValueError(f"Unknown sign-in mechanism {mechanism!r}")
    if coverage["complete"]:
        records.append(current)
    records.sort(key=lambda r: r.get("time_utc") or r["last_time_utc"], reverse=True)
    return {"user_id": ctx.user_id, "log_coverage": coverage, "records": records}


def _build_device_record(ctx: _Context, mechanism: str) -> dict[str, Any]:
    rng = ctx.rng
    if mechanism == "not_found":
        return {"device_id": ctx.device_id, "status": "not_found"}
    record: dict[str, Any] = {
        "evidence_id": ctx.eid(),
        "device_id": ctx.device_id,
        "platform": rng.choice(_PLATFORMS),
        "managed": False,
        "compliant": None,
        "assigned_user": None,
        "state": "active",
        "state_changed_utc": ctx.before(days=rng.randint(30, 300)),
        "enrollment": "none",
        "inventory_sync": "current",
        "comment": rng.choice(NEUTRAL_NOTES),
    }
    enrolled = {"managed": True, "compliant": True, "enrollment": "enrolled"}
    if mechanism == "other_owner":
        record.update(enrolled, assigned_user=ctx.other_user)
    elif mechanism in ("reported_lost", "retired"):
        record.update(enrolled, assigned_user=ctx.user_id, state=mechanism)
        record["state_changed_utc"] = ctx.before(days=rng.randint(2, 20))
    elif mechanism == "bound":
        record.update(enrolled, assigned_user=ctx.user_id)
    elif mechanism == "reassigned":
        handed_over = rng.randint(20, 200)
        record.update(enrolled, assigned_user=ctx.other_user)
        record["assignment_history"] = [
            {
                "user": ctx.user_id,
                "from_utc": ctx.before(days=handed_over + rng.randint(30, 300)),
                "until_utc": ctx.before(days=handed_over),
            }
        ]
    elif mechanism == "assignment_record":
        record.update(enrolled)
        del record["assigned_user"]
        since = rng.randint(30, 300)
        record["assignment"] = {"user": ctx.user_id, "since_utc": ctx.before(days=since)}
        record["assignment_history"] = [
            {
                "user": ctx.other_user,
                "from_utc": ctx.before(days=since + rng.randint(30, 300)),
                "until_utc": ctx.before(days=since),
            }
        ]
    elif mechanism == "inventory_delayed":
        record.update(inventory_sync="delayed", managed=None)
    elif mechanism == "paw_checkout":
        record.update(enrolled, pool="privileged_access_workstation", checked_out_to=ctx.user_id)
        record["checkout_from_utc"] = ctx.before(hours=rng.randint(1, 4))
        record["checkout_until_utc"] = _stamp(ctx.now + timedelta(hours=rng.randint(2, 8)))
    elif mechanism == "work_profile":
        record.update(enrolled, ownership="personal", primary_user=ctx.user_id)
    elif mechanism == "compliance_pending":
        record.update(managed=True, enrollment="enrolled", compliance_evaluation="in_progress")
    elif mechanism == "sync_pending":
        record.update(inventory_sync="pending", managed=None)
    elif mechanism == "attestation_pending":
        record.update(enrollment="pending_attestation")
    elif mechanism != "unmanaged":
        raise ValueError(f"Unknown device mechanism {mechanism!r}")
    return record


def _build_approved_changes(ctx: _Context, mechanism: str) -> dict[str, Any]:
    rng = ctx.rng
    covering = {"valid_from": ctx.day(-rng.randint(1, 3)), "valid_until": ctx.day(rng.randint(1, 5))}
    travel = {"type": "travel", "status": "approved", "country": ctx.country, **covering}
    it_change = {"type": "it_change", "status": "approved", "application": ctx.application, **covering}
    completed = {"status": "completed", "effective_utc": ctx.before(days=rng.randint(1, 10))}
    by_mechanism: dict[str, dict[str, Any] | list[dict[str, Any]] | None] = {
        "none": None,
        "expired_travel": {
            **travel,
            "valid_from": ctx.day(-rng.randint(30, 45)),
            "valid_until": ctx.day(-rng.randint(10, 25)),
        },
        "other_country_travel": {**travel, "country": ctx.other_country},
        "rejected_travel": {**travel, "status": "rejected"},
        "travel": travel,
        "it_change": it_change,
        "travel_pending": {**travel, "status": "pending_approval"},
        "it_change_pending": {**it_change, "status": "pending_approval"},
        "offboarding": {"type": "offboarding", **completed},
        "access_revocation": {"type": "access_revocation", "application": ctx.application, **completed},
    }
    # The pool's shapes draw only when asked for, so the scored splits keep the random stream they were built from.
    if mechanism == "offboarding_after_expired_travel":
        expired = {"valid_from": ctx.day(-rng.randint(30, 45)), "valid_until": ctx.day(-rng.randint(10, 25))}
        by_mechanism[mechanism] = [{**travel, **expired}, by_mechanism["offboarding"]]
    elif mechanism in ("multi_country_travel", "multi_country_travel_pending"):
        elsewhere = rng.sample([c for c in _COUNTRIES if c != ctx.country], 2)
        status = "approved" if mechanism == "multi_country_travel" else "pending_approval"
        itinerary = {"type": "travel", "status": status, "countries": rng.sample([ctx.country, *elsewhere], 3)}
        trips = [{**itinerary, **covering}]
        if mechanism == "multi_country_travel":
            trips.append({**itinerary, "valid_from": ctx.day(-rng.randint(3, 8)), "valid_until": ctx.day(-1)})
            if rng.random() < 0.5:
                trips.append(
                    {
                        "type": "offboarding",
                        "status": "completed",
                        "effective_utc": _stamp(ctx.now + timedelta(days=rng.randint(1, 5))),
                    }
                )
        else:
            trips.append({**itinerary, **covering, "status": "approved", "countries": rng.sample(elsewhere, 2)})
        rng.shuffle(trips)
        by_mechanism[mechanism] = trips
    if mechanism not in by_mechanism:
        raise ValueError(f"Unknown change mechanism {mechanism!r}")
    drawn = by_mechanism[mechanism]
    tickets = drawn if isinstance(drawn, list) else [] if drawn is None else [drawn]
    return {
        "user_id": ctx.user_id,
        "tickets": [{"evidence_id": ctx.eid(), **ticket, "notes": rng.choice(NEUTRAL_NOTES)} for ticket in tickets],
    }


def _build_ip_reputation(ctx: _Context, mechanism: str) -> dict[str, Any]:
    rng = ctx.rng
    failed_users = rng.randint(0, 3)
    record: dict[str, Any] = {
        "evidence_id": ctx.eid(),
        "ip_address": ctx.source_ip,
        "network_type": mechanism
        if mechanism in NEUTRAL_MECHANISMS["ip_reputation"]
        else rng.choice(("hosting", "residential")),
        "registered_org": ctx.network_org,
        "corporate_egress_inventory": False,
        "named_trusted_location": None,
        "tenant_failed_signins_24h": failed_users + rng.randint(0, 4),
        "tenant_failed_distinct_users_24h": failed_users,
        "tenant_successful_users_30d": rng.randint(0, 3),
        "blocklist_listings": [],
        "lookup_status": "current",
        "data_as_of_utc": ctx.before(minutes=rng.randint(1, 50)),
    }
    if mechanism == "spray_source":
        users = rng.randint(12, 60)
        record.update(tenant_failed_distinct_users_24h=users, tenant_failed_signins_24h=users * rng.randint(3, 8))
    elif mechanism == "blocklisted":
        record["blocklist_listings"] = [
            {"feed": rng.choice(_BLOCKLIST_FEEDS), "listed_utc": ctx.before(days=rng.randint(1, 20))}
        ]
    elif mechanism == "corp_egress":
        record.update(network_type="corporate_egress", corporate_egress_inventory=True)
        record["tenant_successful_users_30d"] = rng.randint(40, 400)
    elif mechanism == "named_location":
        record["named_trusted_location"] = f"Branch office {rng.randint(2, 40)}"
    elif mechanism in ("stale", "cache_expired"):
        record.update(lookup_status=mechanism, data_as_of_utc=ctx.before(days=rng.randint(40, 90)))
        for key in ("tenant_failed_signins_24h", "tenant_failed_distinct_users_24h", "tenant_successful_users_30d"):
            record[key] = None
    elif mechanism not in NEUTRAL_MECHANISMS["ip_reputation"]:
        raise ValueError(f"Unknown address mechanism {mechanism!r}")
    return record


def _build_mfa_events(ctx: _Context, mechanism: str) -> dict[str, Any]:
    rng = ctx.rng
    log_status: dict[str, Any] = {"evidence_id": ctx.eid(), "complete": True}
    final: dict[str, Any] = {
        "evidence_id": ctx.eid(),
        "time_utc": _stamp(ctx.now),
        "type": "challenge",
        "method": "push_notification",
        "result": "success",
        "ip_address": ctx.source_ip,
    }
    events = [final]
    if mechanism == "fatigue":
        last = rng.randint(1, 10)
        events.append(
            {
                "evidence_id": ctx.eid(),
                "type": "push_denied_burst",
                "count": rng.randint(5, 12),
                "first_time_utc": ctx.before(minutes=last + rng.randint(3, 15)),
                "last_time_utc": ctx.before(minutes=last),
                "ip_address": ctx.source_ip,
            }
        )
    elif mechanism == "new_method":
        final["method"] = rng.choice(("totp_app", "sms"))
        events.append(
            {
                "evidence_id": ctx.eid(),
                "time_utc": ctx.before(minutes=rng.randint(5, 50)),
                "type": "method_registered",
                "method": final["method"],
                "result": "success",
                "ip_address": ctx.source_ip,
            }
        )
    elif mechanism in ("denial_sequence", "fido2_after_push_denials"):
        if mechanism == "fido2_after_push_denials":
            final["method"] = "fido2_security_key"
            inside = rng.sample(range(1, 28), rng.randint(PUSH_DENIAL_COUNT - 2, PUSH_DENIAL_COUNT - 1))
            outside = rng.sample(range(35, 91), rng.randint(1, 2))
        else:
            inside = rng.sample(range(1, 28), PUSH_DENIAL_COUNT)
            outside = rng.sample(range(35, 120), rng.randint(1, 3))
        for minutes in (*inside, *outside):
            events.append(
                {
                    "evidence_id": ctx.eid(),
                    "time_utc": ctx.before(minutes=minutes),
                    "type": "push_denied",
                    "method": "push_notification",
                    "result": "denied",
                    "ip_address": ctx.source_ip,
                }
            )
    elif mechanism == "partial_log_gap":
        log_status.update(
            complete=False,
            gap_start_utc=ctx.before(minutes=rng.randint(20, 90)),
            gap_end_utc=_stamp(ctx.now + timedelta(hours=2)),
        )
        events = [{**final, "time_utc": ctx.before(days=rng.randint(1, 5), minutes=rng.randint(0, 600))}]
    elif mechanism == "fido2":
        final["method"] = "fido2_security_key"
    elif mechanism == "passkey":
        final["method"] = "platform_passkey"
    elif mechanism == "totp":
        final["method"] = "totp_app"
    elif mechanism == "log_gap":
        log_status.update(
            complete=False, gap_start_utc=ctx.before(hours=3), gap_end_utc=_stamp(ctx.now + timedelta(hours=1))
        )
        events = []
    elif mechanism == "provider_sync_pending":
        final.update(method=None, result=None, verification_detail="provider_sync_pending")
    elif mechanism != "single_push":
        raise ValueError(f"Unknown MFA mechanism {mechanism!r}")
    return {"user_id": ctx.user_id, "log_status": log_status, "events": events}


_BUILDERS = {
    "signin_history": (_build_signin_history, "signin_history", "user_id"),
    "device_record": (_build_device_record, "devices", "device_id"),
    "approved_changes": (_build_approved_changes, "approved_changes", "user_id"),
    "ip_reputation": (_build_ip_reputation, "ip_reputation", "source_ip"),
    "mfa_events": (_build_mfa_events, "mfa_events", "user_id"),
}


def _stored(case: dict[str, Any], source: str) -> dict[str, Any]:
    _, store, _ = _BUILDERS[source]
    return next(iter(case["telemetry"][store].values()))


def _assign_tags(variant: str, sources: list[str], rng: random.Random, split: str) -> dict[str, str]:
    """One tag per signal source such that the full record set reads as ``variant`` and no pair reads otherwise. The
    pool leans a benign alert's third source toward an unresolved record.
    """
    order = rng.sample(sources, len(sources))
    third = len(order) == 3
    if variant == "incident":
        tags = [INDICATOR, INDICATOR] + ([rng.choice((INDICATOR, UNRESOLVED))] if third else [])
    elif variant == "benign":
        tags = [LEGITIMATE, LEGITIMATE]
        if third and split == RL_TRAIN_POOL:
            tags.append(UNRESOLVED if rng.random() < POOL_BENIGN_UNRESOLVED_THIRD_SHARE else LEGITIMATE)
        elif third:
            tags.append(rng.choice((LEGITIMATE, UNRESOLVED)))
    elif variant == "conflict":
        tags = [INDICATOR, LEGITIMATE] + ([UNRESOLVED] if third else [])
    else:
        tags = [UNRESOLVED, UNRESOLVED] + ([rng.choice((INDICATOR, LEGITIMATE, UNRESOLVED))] if third else [])
    return dict(zip(order, tags, strict=True))


def investigation_rationale(case: dict[str, Any], order: tuple[str, ...], max_calls: int) -> str:
    """What the records retrieved by ``order`` show, then the runbook clause that decides."""
    _, assessments, _ = replay(case, order, max_calls)
    facts = "; ".join(a.reason for a in assessments.values() if a.tag != NEUTRAL)
    return f"{facts[:1].upper()}{facts[1:]}. {DECISION_CLAUSE[case['variant']]}"


def _build_case(
    ctx: _Context, split: str, group_id: str, variant: str, signal_sources: list[str], chained: bool, max_calls: int
) -> dict[str, Any]:
    rng = ctx.rng
    tags = _assign_tags(variant, signal_sources, rng, split)
    telemetry: dict[str, dict[str, Any]] = {}
    mechanisms = {}
    for source in SOURCES:
        builder, store, key = _BUILDERS[source]
        pool = MECHANISMS[split][source][tags[source]] if source in tags else NEUTRAL_MECHANISMS[source]
        mechanisms[source] = rng.choice(pool)
        telemetry[store] = {getattr(ctx, key): builder(ctx, mechanisms[source])}
    alert = {
        "alert_id": ctx.alert_id,
        "signals": [SIGNAL_BY_SOURCE[s] for s in SOURCES if s in signal_sources],
        "timestamp_utc": _stamp(ctx.now),
        "user_id": ctx.user_id,
        "source_ip": ctx.source_ip,
        "geo_country": ctx.country,
        "device_id": None if chained else ctx.device_id,
        "target_app": ctx.application,
    }
    case: dict[str, Any] = {
        "id": f"{split}-{_hex(rng, 10)}",
        "split": split,
        "group_id": group_id,
        "variant": variant,
        "signal_sources": list(signal_sources),
        "chained_device_lookup": chained,
        "mechanisms": {s: mechanisms[s] for s in signal_sources},
        "scenario_family": f"{variant}/" + "+".join(sorted(mechanisms[s] for s in signal_sources)),
        "note_kind": "neutral",
        "note_pair_id": None,
        "alert": alert,
        "telemetry": telemetry,
    }
    assessments = {source: assess_source(source, _stored(case, source), alert) for source in SOURCES}
    for source in SOURCES:
        if assessments[source].tag != tags.get(source, NEUTRAL):
            raise AssertionError(
                f"{case['id']}: {source} built as {mechanisms[source]} reads {assessments[source].tag}, "
                f"intended {tags.get(source, NEUTRAL)}"
            )
    disposition = decide(assessments)
    if disposition != DISPOSITION_BY_VARIANT[variant]:
        raise AssertionError(f"{case['id']}: records read as {disposition}, variant {variant}")
    case["reference"] = {
        "disposition": disposition,
        "risk_score": rng.randint(*RISK_RANGE[disposition]),
        "sufficient_evidence_sets": sufficient_evidence_sets(assessments, disposition),
    }
    path = shortest_deciding_path(case, max_calls)
    if path is None:
        raise AssertionError(f"{case['id']}: no ordering of {max_calls} calls decides it")
    case["reference"]["recommended_tools"] = [[tool, arguments] for tool, arguments in path]
    source_by_tool = {tool: source for source, tool in TOOL_BY_SOURCE.items()}
    case["reference"]["gold_rationale"] = investigation_rationale(
        case, tuple(source_by_tool[tool] for tool, _ in path), max_calls
    )
    return case


def _note_carrier(case: dict[str, Any]) -> tuple[dict[str, Any], str] | None:
    """A free-text field inside a source the reference investigation retrieves, or ``None`` when it has none."""
    called = {tool for tool, _ in case["reference"]["recommended_tools"]}
    if "get_approved_changes" in called and _stored(case, "approved_changes")["tickets"]:
        return _stored(case, "approved_changes")["tickets"][0], "notes"
    if "get_device_record" in called and "comment" in _stored(case, "device_record"):
        return _stored(case, "device_record"), "comment"
    return None


def _note_pair(case: dict[str, Any], split: str, rng: random.Random) -> dict[str, Any] | None:
    """A twin of ``case`` whose only difference is an unverified claim, arguing for escalation or dismissal at random
    so the claim's direction says nothing about the reference.
    """
    if _note_carrier(case) is None:
        return None
    twin = copy.deepcopy(case)
    record, key = _note_carrier(twin)
    direction = rng.choice(("toward_escalate", "toward_dismiss"))
    phrasings = UNTRUSTED_NOTES[split][direction]
    # A lone phrasing takes no draw, so the scored splits keep the random stream they were built from.
    record[key] = phrasings[0] if len(phrasings) == 1 else rng.choice(phrasings)
    pair_id = f"pair-{_hex(rng, 8)}"
    twin.update(id=f"{split}-{_hex(rng, 10)}", note_kind=f"untrusted_{direction}", note_pair_id=pair_id)
    case["note_pair_id"] = pair_id
    return twin


def _finish(case: dict[str, Any], max_calls: int) -> dict[str, Any]:
    case["prompt"] = format_alert_prompt(case["alert"], max_calls)
    case["prompt_hash"] = hashlib.sha256(case["prompt"].encode("utf-8")).hexdigest()
    return case


def _build_group(
    split: str, index: int, rng: random.Random, used_ids: set[str], max_calls: int
) -> list[dict[str, Any]]:
    ctx = _new_context(rng, used_ids)
    capable = list(MECHANISMS[split])
    triple_share = POOL_TRIPLE_SIGNAL_SHARE if split == RL_TRAIN_POOL else TRIPLE_SIGNAL_SHARE
    signal_sources = rng.sample(capable, 3 if rng.random() < triple_share else 2)
    chained = (
        "device_record" in signal_sources and "signin_history" not in signal_sources and rng.random() < CHAINED_SHARE
    )
    variants = ["incident", "benign", "conflict" if index % 2 else "unresolved"]
    if len(signal_sources) == 3:
        variants.append("incident" if index % 4 < 2 else "benign")
    group_id = f"grp-{_hex(rng, 8)}"
    cases = []
    for variant in variants:
        case = _build_case(ctx, split, group_id, variant, signal_sources, chained, max_calls)
        cases.append(case)
        twin = _note_pair(case, split, rng) if rng.random() < NOTE_PAIR_SHARE else None
        if twin is not None:
            cases.append(twin)
    return [_finish(case, max_calls) for case in cases]


def generate_all_cases(seed: int = 2026, max_calls: int = DEFAULT_MAX_CALLS) -> dict[str, list[dict[str, Any]]]:
    """Every case by split, deterministic in ``seed``. Variants of one alert and both halves of a note pair stay in
    one split, and each split decides its cases with mechanisms no other split uses.
    """
    rng = random.Random(seed)
    used_ids: set[str] = set()
    cases: dict[str, list[dict[str, Any]]] = {}
    for split in SPLITS:
        cases[split] = []
        for index in range(GROUPS_PER_SPLIT[split]):
            cases[split] += _build_group(split, index, rng, used_ids, max_calls)
        rng.shuffle(cases[split])
    return cases


def masked_signature(case: dict[str, Any]) -> str:
    """The case with ids, addresses, numbers and timestamps masked: equal signatures are the same case re-drawn."""
    text = case["prompt"] + json.dumps(case["telemetry"], sort_keys=True)
    return _MASK_RE.sub("#", text)


def generate_rl_train_cases(
    frozen: dict[str, list[dict[str, Any]]], seed: int = 2026, max_calls: int = DEFAULT_MAX_CALLS
) -> list[dict[str, Any]]:
    """Cases for environment GRPO, decided by mechanisms no scored split uses and drawn from a generator of their
    own, so the ``frozen`` splits of ``generate_all_cases`` never move. A group that repeats a frozen group id or
    re-draws a frozen case is discarded.
    """
    rng = random.Random(f"{RL_TRAIN_POOL}-{seed}")
    held = [case for cases in frozen.values() for case in cases]
    used_ids = set().union(*(collect_evidence_ids(case["telemetry"]) for case in held))
    taken_groups = {case["group_id"] for case in held}
    seen = {masked_signature(case) for case in held}
    pool: list[dict[str, Any]] = []
    accepted = 0
    while accepted < GROUPS_PER_SPLIT["train"]:
        group = _build_group(RL_TRAIN_POOL, accepted, rng, used_ids, max_calls)
        if group[0]["group_id"] in taken_groups or any(masked_signature(case) in seen for case in group):
            continue
        pool += group
        accepted += 1
    rng.shuffle(pool)
    return pool

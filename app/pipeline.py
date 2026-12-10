from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from app.evaluator import CompiledRuleset, evaluate_ruleset
from app.features import HistoryEntry
from app.validator import MONEY_IN_TYPES, MONEY_OUT_TYPES

ACK_RESPONSE: dict[str, Any] = {
    "decision": "ACK",
    "reason_codes": ["NONE"],
    "matched_rules": [],
    "actions": [],
}


@dataclass
class OpenHold:
    seq: int
    account_id: str
    amount: int
    is_internal: bool
    receiver_account_id: str | None


@dataclass
class BankLedgerState:
    hold_capacity_per_hour: int
    balances: dict[str, int]
    frozen_accounts: set[str] = field(default_factory=set)
    holds_per_hour: dict[str, int] = field(default_factory=dict)
    open_holds: dict[int, OpenHold] = field(default_factory=dict)
    confirmed_fraud_payees: set[str] = field(default_factory=set)
    # seq -> event dict for all previously processed valid non-duplicate events
    events_by_seq: dict[int, dict[str, Any]] = field(default_factory=dict)
    history: list[HistoryEntry] = field(default_factory=list)
    ruleset: CompiledRuleset = field(
        default_factory=lambda: CompiledRuleset(
            version="empty",
            default_decision="APPROVE",
            default_reason="NONE",
            rules=[],
        )
    )


def _format_fact_val(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def _build_explanation(
    decision: str,
    reason_codes: list[str],
    matched_rules: list[str],
    facts: dict[str, Any] | None,
) -> str:
    reasons_str = ", ".join(reason_codes)
    if matched_rules:
        rules_str = ", ".join(matched_rules)
        base = f"{decision} by {rules_str} ({reasons_str})"
    else:
        base = f"{decision} ({reasons_str})"
    if facts:
        facts_str = ", ".join(f"{k}={_format_fact_val(v)}" for k, v in facts.items())
        return f"{base}; facts: {facts_str}."
    return f"{base}."


def _handle_analyst_verdict(state: BankLedgerState, event: dict[str, Any]) -> None:
    ref_seq: int = event["ref_seq"]
    verdict: str = event["verdict"]

    ref_event = state.events_by_seq.get(ref_seq)
    if ref_event is None:
        # Never processed, given up, or still in the future -> no effect
        return

    # 1. FRAUD verdict on a TRANSFER marks counterparty as confirmed_fraud regardless of earlier decision
    if verdict == "FRAUD" and ref_event["type"] == "TRANSFER":
        cp_acc = ref_event["counterparty"]["account_id"]
        state.confirmed_fraud_payees.add(cp_acc)

    # 2. If stored decision was an open HOLD, resolve it once
    hold = state.open_holds.pop(ref_seq, None)
    if hold is None:
        return

    if verdict == "FRAUD":
        # Release reserved amount back to sender
        state.balances[hold.account_id] += hold.amount
    elif verdict == "LEGIT":
        # Capture reservation (already deducted from sender); if INTERNAL, credit receiver now
        if hold.is_internal and hold.receiver_account_id is not None:
            state.balances[hold.receiver_account_id] += hold.amount


def process_event_in_pipeline(
    state: BankLedgerState,
    event: dict[str, Any],
    ts: datetime,
) -> dict[str, Any]:
    """Execute Problem Statement §10 decision pipeline for a valid, new, in-order event."""
    etype = event["type"]
    seq = event["seq"]

    # Non-money events
    if etype not in MONEY_IN_TYPES and etype not in MONEY_OUT_TYPES:
        if etype == "ANALYST_VERDICT":
            _handle_analyst_verdict(state, event)
        state.events_by_seq[seq] = event
        state.history.append(HistoryEntry(seq=seq, ts=ts, event=event))
        return dict(ACK_RESPONSE)

    account_id: str = event["account_id"]
    amount: int = event["amount"]

    # Step 1: Money coming in (always credited, even into a frozen account; no rules; no facts)
    if etype in MONEY_IN_TYPES:
        state.balances[account_id] += amount
        bal_after = state.balances[account_id]
        state.events_by_seq[seq] = event
        state.history.append(HistoryEntry(seq=seq, ts=ts, event=event))
        return {
            "decision": "APPROVE",
            "reason_codes": ["NONE"],
            "matched_rules": [],
            "actions": [],
            "balance_after": bal_after,
            "explanation": _build_explanation("APPROVE", ["NONE"], [], None),
        }

    # Step 2: Frozen account (no rules, no facts)
    if account_id in state.frozen_accounts:
        bal_after = state.balances[account_id]
        state.events_by_seq[seq] = event
        state.history.append(HistoryEntry(seq=seq, ts=ts, event=event))
        return {
            "decision": "DECLINE",
            "reason_codes": ["ACCOUNT_FROZEN"],
            "matched_rules": [],
            "actions": [],
            "balance_after": bal_after,
            "explanation": _build_explanation("DECLINE", ["ACCOUNT_FROZEN"], [], None),
        }

    # Step 3: Insufficient funds (no rules, no facts)
    avail_before = state.balances[account_id]
    if avail_before < amount:
        state.events_by_seq[seq] = event
        state.history.append(HistoryEntry(seq=seq, ts=ts, event=event))
        return {
            "decision": "DECLINE",
            "reason_codes": ["INSUFFICIENT_FUNDS"],
            "matched_rules": [],
            "actions": [],
            "balance_after": avail_before,
            "explanation": _build_explanation("DECLINE", ["INSUFFICIENT_FUNDS"], [], None),
        }

    # Step 4: Rule engine
    eval_res = evaluate_ruleset(
        ruleset=state.ruleset,
        event=event,
        ts=ts,
        available_balance=avail_before,
        confirmed_fraud_payees=state.confirmed_fraud_payees,
        history=state.history,
    )

    decision = eval_res.decision
    reason_codes = list(eval_res.reason_codes)
    matched_rules = list(eval_res.matched_rules)
    facts = eval_res.facts

    # Step 5: Hold capacity (by Dhaka hour YYYY-MM-DDTHH of event.ts)
    hour_key = ts.strftime("%Y-%m-%dT%H")
    if decision == "HOLD":
        used = state.holds_per_hour.get(hour_key, 0)
        if used >= state.hold_capacity_per_hour:
            decision = "APPROVE"
            reason_codes = ["HOLD_CAPACITY_EXCEEDED"]
            # matched_rules does NOT change; capacity is NOT consumed

    # Step 6: Freeze
    actions: list[dict[str, Any]] = []
    if decision == "DECLINE" and eval_res.should_freeze:
        actions = [{"type": "FREEZE", "account_id": account_id}]
        state.frozen_accounts.add(account_id)

    # Step 7: Apply money effect & record history
    is_internal = etype == "TRANSFER" and event["rail"] == "INTERNAL"
    receiver_acc = event["counterparty"]["account_id"] if is_internal else None

    if decision == "APPROVE":
        state.balances[account_id] -= amount
        if is_internal and receiver_acc is not None:
            state.balances[receiver_acc] += amount
    elif decision == "HOLD":
        state.balances[account_id] -= amount
        state.holds_per_hour[hour_key] = state.holds_per_hour.get(hour_key, 0) + 1
        state.open_holds[seq] = OpenHold(
            seq=seq,
            account_id=account_id,
            amount=amount,
            is_internal=is_internal,
            receiver_account_id=receiver_acc,
        )
    # DECLINE changes no balances

    bal_after = state.balances[account_id]
    state.events_by_seq[seq] = event
    state.history.append(HistoryEntry(seq=seq, ts=ts, event=event))

    return {
        "decision": decision,
        "reason_codes": reason_codes,
        "matched_rules": matched_rules,
        "actions": actions,
        "balance_after": bal_after,
        "facts": facts,
        "explanation": _build_explanation(decision, reason_codes, matched_rules, facts),
    }

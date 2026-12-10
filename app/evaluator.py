from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from app.features import (
    BUILTIN_FACT_KEYWORDS,
    FEATURE_KEYWORDS,
    HistoryEntry,
    resolve_fact,
)
from app.validator import is_strict_int

# Configurable switch for multi-rule resolution when stop=False and multiple rules match
# "SEVERITY": DECLINE > HOLD > APPROVE (default)
# "FIRST": first matched rule wins
# "LAST": last matched rule wins
MULTI_RULE_MODE: str = "SEVERITY"

_SEVERITY = {"APPROVE": 0, "HOLD": 1, "DECLINE": 2}


@dataclass(frozen=True)
class CompiledRule:
    id: str
    priority: int
    enabled: bool
    when: dict[str, Any]
    decision: str
    reason: str
    freeze: bool
    stop: bool


@dataclass(frozen=True)
class CompiledRuleset:
    version: str
    default_decision: str
    default_reason: str
    rules: list[CompiledRule]


@dataclass
class EvalResult:
    decision: str
    reason_codes: list[str]
    matched_rules: list[str]
    should_freeze: bool
    facts: dict[str, Any]


def _json_type(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, str):
        return "str"
    if isinstance(v, list):
        return "list"
    return "other"


def _strict_eq(a: Any, b: Any) -> bool:
    if _json_type(a) != _json_type(b):
        return False
    return a == b


def _nfc_lower(s: str) -> str:
    return unicodedata.normalize("NFC", s).lower()


def collect_referenced_facts(cond: dict[str, Any], out: list[str]) -> None:
    """Collect all fact keywords referenced in a condition AST in traversal order."""
    if "fact" in cond:
        f = cond["fact"]
        if isinstance(f, str):
            out.append(f)
    elif "all" in cond:
        for child in cond["all"]:
            collect_referenced_facts(child, out)
    elif "any" in cond:
        for child in cond["any"]:
            collect_referenced_facts(child, out)
    elif "not" in cond:
        collect_referenced_facts(cond["not"], out)


def eval_condition(
    cond: dict[str, Any],
    fact_getter: Any,
) -> bool:
    if "all" in cond:
        return all(eval_condition(c, fact_getter) for c in cond["all"])
    if "any" in cond:
        return any(eval_condition(c, fact_getter) for c in cond["any"])
    if "not" in cond:
        return not eval_condition(cond["not"], fact_getter)

    fact_name = cond["fact"]
    op = cond["op"]
    expected = cond.get("value")

    actual = fact_getter(fact_name)

    if op == "is_missing":
        return actual is None

    # For EVERY operator except is_missing, missing/null -> False
    if actual is None:
        return False

    if op == "eq":
        if _json_type(actual) != _json_type(expected):
            return False
        return actual == expected

    if op == "neq":
        if _json_type(actual) != _json_type(expected):
            return False
        return actual != expected

    if op in ("gt", "gte", "lt", "lte"):
        if not is_strict_int(actual) or not is_strict_int(expected):
            return False
        if op == "gt":
            return actual > expected
        if op == "gte":
            return actual >= expected
        if op == "lt":
            return actual < expected
        return actual <= expected

    if op in ("in", "not_in"):
        if not isinstance(expected, list):
            return False
        matched = any(_strict_eq(actual, elem) for elem in expected)
        return matched if op == "in" else not matched

    if op == "contains_any":
        if not isinstance(actual, str) or not isinstance(expected, list):
            return False
        if not expected:
            return False
        norm_actual = _nfc_lower(actual)
        for elem in expected:
            if isinstance(elem, str) and _nfc_lower(elem) in norm_actual:
                return True
        return False

    return False


def evaluate_ruleset(
    ruleset: CompiledRuleset,
    event: dict[str, Any],
    ts: datetime,
    available_balance: int,
    confirmed_fraud_payees: set[str],
    history: list[HistoryEntry],
) -> EvalResult:
    # Sort enabled rules by (priority, id) in ascending Unicode code-point order
    enabled_rules = sorted(
        (r for r in ruleset.rules if r.enabled),
        key=lambda r: (r.priority, r.id),
    )

    fact_cache: dict[str, Any] = {}

    def get_fact(kw: str) -> Any:
        return resolve_fact(
            kw, event, ts, available_balance, confirmed_fraud_payees, history, fact_cache
        )

    # Pre-collect EVERY built-in fact and f.* feature read by ANY enabled rule
    # (even after a stop: true rule). NEVER include event.*, disabled rules, or unknown keywords.
    echo_facts: dict[str, Any] = {}
    for rule in enabled_rules:
        refs: list[str] = []
        collect_referenced_facts(rule.when, refs)
        for kw in refs:
            if (kw in BUILTIN_FACT_KEYWORDS or kw in FEATURE_KEYWORDS) and kw not in echo_facts:
                echo_facts[kw] = get_fact(kw)

    matched: list[CompiledRule] = []
    for rule in enabled_rules:
        if eval_condition(rule.when, get_fact):
            matched.append(rule)
            if rule.stop:
                break

    if not matched:
        return EvalResult(
            decision=ruleset.default_decision,
            reason_codes=[ruleset.default_reason],
            matched_rules=[],
            should_freeze=False,
            facts=echo_facts,
        )

    matched_ids = [r.id for r in matched]

    if MULTI_RULE_MODE == "FIRST":
        final_decision = matched[0].decision
    elif MULTI_RULE_MODE == "LAST":
        final_decision = matched[-1].decision
    else:  # "SEVERITY"
        final_decision = max(matched, key=lambda r: _SEVERITY[r.decision]).decision

    # Order-preserving unique non-"NONE" reason codes; ["NONE"] if all are "NONE"
    reasons: list[str] = []
    for r in matched:
        if r.reason != "NONE" and r.reason not in reasons:
            reasons.append(r.reason)
    if not reasons:
        reasons = ["NONE"]

    should_freeze = (
        final_decision == "DECLINE"
        and any(r.decision == "DECLINE" and r.freeze for r in matched)
    )

    return EvalResult(
        decision=final_decision,
        reason_codes=reasons,
        matched_rules=matched_ids,
        should_freeze=should_freeze,
        facts=echo_facts,
    )

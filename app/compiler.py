from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
import tempfile
import unicodedata
from pathlib import Path
from typing import Any, Protocol

from google import genai
from google.genai import types

from app.evaluator import CompiledRule, CompiledRuleset, eval_condition
from app.features import ALL_KNOWN_KEYWORDS, FEATURE_SPECS
from app.validator import (
    VALID_AGE_BANDS,
    VALID_ENTRY_MODES,
    VALID_EVENT_TYPES,
    VALID_RAILS,
    VALID_SEGMENTS,
    VALID_VERDICTS,
    is_strict_int,
)

_ENUM_FACT_VALUES: dict[str, frozenset[str]] = {
    "event.rail": VALID_RAILS,
    "event.customer.segment": VALID_SEGMENTS,
    "event.customer.age_band": VALID_AGE_BANDS,
    "event.entry_mode": VALID_ENTRY_MODES,
    "event.verdict": VALID_VERDICTS,
    "event.type": VALID_EVENT_TYPES,
}


class CompilationError(Exception):
    """Raised when a ruleset genuinely cannot be compiled."""


class RuleCompiler(Protocol):
    async def compile_ruleset(self, raw_ruleset: dict[str, Any]) -> CompiledRuleset:
        ...


# =============================================================================
# Stub compiler (kept for pure offline unit tests)
# =============================================================================
_NIGHT0_R1_TEXT = (
    "If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer to a payee they have "
    "never paid before, and on top of both of those either the amount is 50000 Taka or more or the account "
    "has already sent 1 or more outgoing payments (transfers, MFS cash-outs, card payments or bill payments) "
    "in the 10 minutes before this one, then decline it as an account takeover, freeze the account, and don't "
    "check any further rules."
)
_NIGHT0_R2_1_TEXT = (
    "Decline it as an account takeover and freeze the account when three things come together: the "
    "customer's latest SIM swap was 60 minutes ago or less, it's a transfer to a payee this customer has "
    "never paid before, and either the amount is at least 50000 Taka or this account already made at least 1 "
    "outgoing payment (a transfer, MFS cash-out, card payment or bill payment) in the 10 minutes before this "
    "one. Once that matches, don't check any further rules."
)
_NIGHT0_R2_2_TEXT = (
    "If the customer has failed to log in 2 or more times in the 45 minutes before this event, and their "
    "SIM was swapped 60 minutes ago or less, hold it for the analysts as an account takeover, and keep "
    "checking the rest."
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


_STUB_TABLE: dict[str, dict[str, Any]] = {
    _sha256_text(_NIGHT0_R1_TEXT): {
        "when": {
            "all": [
                {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                {"fact": "counterparty.is_new", "op": "eq", "value": True},
                {
                    "any": [
                        {"fact": "event.amount", "op": "gte", "value": 50000},
                        {"fact": "f.out_count_10m", "op": "gte", "value": 1},
                    ]
                },
            ]
        },
        "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
        "stop": True,
    },
    _sha256_text(_NIGHT0_R2_1_TEXT): {
        "when": {
            "all": [
                {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                {"fact": "counterparty.is_new", "op": "eq", "value": True},
                {
                    "any": [
                        {"fact": "event.amount", "op": "gte", "value": 50000},
                        {"fact": "f.out_count_10m", "op": "gte", "value": 1},
                    ]
                },
            ]
        },
        "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
        "stop": True,
    },
    _sha256_text(_NIGHT0_R2_2_TEXT): {
        "when": {
            "all": [
                {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
                {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
            ]
        },
        "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
        "stop": False,
    },
}


class StubRuleCompiler:
    async def compile_ruleset(self, raw_ruleset: dict[str, Any]) -> CompiledRuleset:
        version = raw_ruleset.get("version", "unknown")
        default = raw_ruleset.get("default", {"decision": "APPROVE", "reason": "NONE"})
        compiled_rules: list[CompiledRule] = []
        for r in raw_ruleset.get("rules", []):
            if not r.get("enabled", True):
                continue
            spec = r["_compiled"] if "_compiled" in r else _STUB_TABLE.get(_sha256_text(r["text"]))
            if spec is None:
                raise CompilationError(f"StubRuleCompiler has no entry for rule {r['id']}")
            then = spec["then"]
            compiled_rules.append(
                CompiledRule(
                    id=r["id"],
                    priority=r["priority"],
                    enabled=True,
                    when=spec["when"],
                    decision=then["decision"],
                    reason=then["reason"],
                    freeze=bool(then.get("freeze", False)),
                    stop=bool(spec["stop"]),
                )
            )
        return CompiledRuleset(
            version=version,
            default_decision=default["decision"],
            default_reason=default["reason"],
            rules=compiled_rules,
        )


# =============================================================================
# Stage A: Safe Regex Outcome Extractor & Text Utilities
# =============================================================================
_QUOTED_RE = re.compile(r'"([^"]*)"')
_WINDOW_PHRASE_RE = re.compile(
    r"\b(?:in\s+the\s+(?:last\s+|past\s+)?|over\s+the\s+(?:last\s+|past\s+)?)(\d+)\s+minutes?\b",
    re.IGNORECASE,
)

VALID_DECISIONS = frozenset({"APPROVE", "HOLD", "DECLINE"})
VALID_REASONS = frozenset({
    "ACCOUNT_TAKEOVER",
    "MULE_ACTIVITY",
    "SOCIAL_ENGINEERING_SCAM",
    "CARD_TESTING",
    "DORMANT_REACTIVATION",
    "NONE",
})
VALID_OPS = frozenset({"eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in", "contains_any", "is_missing"})

_REASON_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\baccount\s+takeover\b", re.I), "ACCOUNT_TAKEOVER"),
    (re.compile(r"\bmule\s+activity\b", re.I), "MULE_ACTIVITY"),
    (re.compile(r"\bsocial\s+engineering\s+scam\b", re.I), "SOCIAL_ENGINEERING_SCAM"),
    (re.compile(r"\bcard\s+testing\b", re.I), "CARD_TESTING"),
    (re.compile(r"\bdormant\s+reactivation\b", re.I), "DORMANT_REACTIVATION"),
    (re.compile(r"\bno\s+fraud\s+reason\b", re.I), "NONE"),
]


def strip_quoted_strings(text: str) -> tuple[str, list[str]]:
    quoted = _QUOTED_RE.findall(text)
    unquoted = _QUOTED_RE.sub(" ", text)
    return unquoted, quoted


def extract_outcome_regex(rule_text: str) -> dict[str, Any]:
    """Deterministically extract decision, reason, freeze, stop from unquoted rule text."""
    unquoted, _ = strip_quoted_strings(rule_text)
    out: dict[str, Any] = {}

    # Decision: spec §1.7 guarantees "approve it", "hold it", "decline it" (allow "this"/"the" variants too)
    dec_hits: set[str] = set()
    for pat, val in (
        (r"\bapprove\s+(?:it|this|the)\b", "APPROVE"),
        (r"\bhold\s+(?:it|this|the)\b", "HOLD"),
        (r"\bdecline\s+(?:it|this|the)\b", "DECLINE"),
    ):
        if re.search(pat, unquoted, re.I):
            dec_hits.add(val)
    if len(dec_hits) == 1:
        out["decision"] = next(iter(dec_hits))

    # Reason
    reason_hits: set[str] = set()
    for pat, code in _REASON_PATTERNS:
        if pat.search(unquoted):
            reason_hits.add(code)
    if len(reason_hits) == 1:
        out["reason"] = next(iter(reason_hits))

    # Freeze (only on DECLINE rules; require "account" so condition text like "frozen" never false-triggers)
    has_freeze = bool(re.search(r"\bfreez(?:e|ing)\s+(?:the\s+|their\s+|this\s+)?account\b", unquoted, re.I))
    out["freeze"] = has_freeze

    # Stop
    has_stop_true = bool(re.search(r"\bfurther\s+rules\b", unquoted, re.I))
    has_stop_false = bool(re.search(r"\bkeep\s+checking\b", unquoted, re.I))
    if has_stop_true and not has_stop_false:
        out["stop"] = True
    elif has_stop_false and not has_stop_true:
        out["stop"] = False

    return out


def is_complex_rule_text(rule_text: str) -> bool:
    """Fast heuristic to decide whether to fire 2 parallel samples upfront."""
    unquoted, _ = strip_quoted_strings(rule_text)
    low = unquoted.lower()
    if any(
        k in low
        for k in (
            "not the case",
            "either ",
            "any one of",
            "empty list",
            "the number ",
            "the string ",
            "none of these",
            "risk score",
        )
    ):
        return True
    # Unusual window number in text
    valid_windows = {5, 10, 15, 20, 25, 30, 45, 60, 90, 120}
    for m in _WINDOW_PHRASE_RE.findall(unquoted):
        if int(m) not in valid_windows:
            return True
    return False


# =============================================================================
# Stage C: Deterministic AST Verifier & Semantic Equivalence Checker
# =============================================================================
def _walk_condition(
    cond: Any,
    depth: int,
    errors: list[str],
    facts_used: list[str],
    ops_used: list[str],
    str_values: list[str],
    ci_str_values: list[str],
    leaf_nodes: list[dict[str, Any]],
) -> None:
    if depth > 5:
        errors.append(f"Condition nesting depth exceeded 5 (depth={depth}).")
        return
    if not isinstance(cond, dict):
        errors.append(f"Condition node must be a dict, got {type(cond).__name__}.")
        return

    keys = set(cond.keys())
    if "all" in cond:
        if keys != {"all"} or not isinstance(cond["all"], list):
            errors.append("'all' condition must have only key 'all' with a list value.")
            return
        for c in cond["all"]:
            _walk_condition(c, depth + 1, errors, facts_used, ops_used, str_values, ci_str_values, leaf_nodes)
        return

    if "any" in cond:
        if keys != {"any"} or not isinstance(cond["any"], list):
            errors.append("'any' condition must have only key 'any' with a list value.")
            return
        for c in cond["any"]:
            _walk_condition(c, depth + 1, errors, facts_used, ops_used, str_values, ci_str_values, leaf_nodes)
        return

    if "not" in cond:
        if keys != {"not"}:
            errors.append("'not' condition must have only key 'not'.")
            return
        _walk_condition(cond["not"], depth + 1, errors, facts_used, ops_used, str_values, ci_str_values, leaf_nodes)
        return

    # Leaf node
    if "fact" not in cond or "op" not in cond:
        errors.append(f"Leaf condition missing 'fact' or 'op': {cond}")
        return
    fact = cond["fact"]
    op = cond["op"]
    val = cond.get("value")

    if not isinstance(fact, str) or not fact:
        errors.append(f"Invalid fact name: {fact!r}")
        return
    if fact not in ALL_KNOWN_KEYWORDS and not fact.startswith("unknown."):
        errors.append(
            f"Unknown/misspelled fact '{fact}'. Must be an exact keyword from the table or 'unknown.<slug>'."
        )
    facts_used.append(fact)

    if op not in VALID_OPS:
        errors.append(f"Invalid operator '{op}' on fact '{fact}'.")
        return
    ops_used.append(op)
    leaf_nodes.append(cond)

    if op in ("gt", "gte", "lt", "lte"):
        if not is_strict_int(val):
            errors.append(f"Operator '{op}' on '{fact}' requires integer value, got {val!r}.")
    elif op in ("in", "not_in"):
        if not isinstance(val, list):
            errors.append(f"Operator '{op}' on '{fact}' requires list value, got {val!r}.")
        else:
            for elem in val:
                if isinstance(elem, str):
                    str_values.append(elem)
    elif op == "contains_any":
        if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
            errors.append(f"Operator 'contains_any' on '{fact}' requires list of strings, got {val!r}.")
        else:
            ci_str_values.extend(val)
    elif op in ("eq", "neq"):
        if isinstance(val, str):
            str_values.append(val)


def verify_compiled_rule(spec: dict[str, Any], rule_text: str) -> list[str]:
    """Return list of verification error messages (empty list = PASS)."""
    errors: list[str] = []
    if not isinstance(spec, dict):
        return ["Top-level compiled output must be a JSON object."]

    when = spec.get("when")
    then = spec.get("then")
    stop = spec.get("stop")

    if not isinstance(when, dict):
        errors.append("Missing or non-object 'when' condition.")
    if not isinstance(then, dict):
        errors.append("Missing or non-object 'then' outcome.")
    else:
        if then.get("decision") not in VALID_DECISIONS:
            errors.append(f"Invalid then.decision: {then.get('decision')!r}")
        if then.get("reason") not in VALID_REASONS:
            errors.append(f"Invalid then.reason: {then.get('reason')!r}")
        if "freeze" in then and not isinstance(then["freeze"], bool):
            errors.append(f"then.freeze must be boolean, got {then.get('freeze')!r}")
    if not isinstance(stop, bool):
        errors.append(f"'stop' must be boolean, got {stop!r}")

    facts_used: list[str] = []
    ops_used: list[str] = []
    str_values: list[str] = []
    ci_str_values: list[str] = []
    leaf_nodes: list[dict[str, Any]] = []
    if isinstance(when, dict):
        _walk_condition(when, 1, errors, facts_used, ops_used, str_values, ci_str_values, leaf_nodes)

    unquoted, quoted = strip_quoted_strings(rule_text)
    unquoted_low = unquoted.lower()
    unquoted_nums = set(re.findall(r"\b\d+\b", unquoted))

    # 1. Window-number cross-check: any windowed feature f.*_{N}m MUST have N in unquoted text
    for f in facts_used:
        fspec = FEATURE_SPECS.get(f)
        if fspec is not None and fspec.window_mins is not None:
            w_str = str(fspec.window_mins)
            if w_str not in unquoted_nums:
                errors.append(
                    f"Feature '{f}' uses window {w_str} minutes, but '{w_str}' does not appear in the rule text. "
                    f"If the text asks for an unsupported window, emit 'unknown.<slug>' instead."
                )

    # 2. All quoted strings from rule_text must appear in AST string values
    # Exact NFC match for eq/neq/in/not_in; case-insensitive NFC match for contains_any
    str_set_nfc = {unicodedata.normalize("NFC", s) for s in str_values}
    ci_set_nfc = {unicodedata.normalize("NFC", s).lower() for s in ci_str_values}
    for q in quoted:
        q_nfc = unicodedata.normalize("NFC", q)
        if q_nfc not in str_set_nfc and q_nfc.lower() not in ci_set_nfc:
            errors.append(
                f"Quoted literal \"{q}\" from rule text is missing or altered in AST string values."
            )

    # 3. counterparty.is_new vs event.counterparty.first_seen guard
    if (
        ("never paid before" in unquoted_low or "new payee" in unquoted_low)
        and "event.counterparty.first_seen" in facts_used
        and "counterparty.is_new" not in facts_used
    ):
        errors.append(
            "Rule text refers to a payee never paid before / new payee: MUST use built-in fact "
            "'counterparty.is_new' (eq true/false), NOT 'event.counterparty.first_seen'."
        )

    # 3. Include-current vs exclude-current swap catcher for confusing pairs
    says_incl = bool(re.search(r"\bincluding\s+(?:this|the\s+current)\b|\bthis\s+event\s+also\s+counts\b", unquoted_low))
    says_excl = bool(re.search(r"\bnot\s+counting\s+this\b|\bdoes\s+not\s+count\b|\bexcluding\s+this\b", unquoted_low))
    if says_incl and not says_excl:
        if "f.payers_60m" in facts_used:
            errors.append("Rule says current event is included, so use 'f.senders_to_cp_60m' instead of 'f.payers_60m'.")
        if "f.out_sum_30m" in facts_used:
            errors.append("Rule says current event is included, so use 'f.out_sum_30m_inc' instead of 'f.out_sum_30m'.")
    if says_excl and not says_incl:
        if "f.senders_to_cp_60m" in facts_used:
            errors.append("Rule says current event is excluded, so use 'f.payers_60m' instead of 'f.senders_to_cp_60m'.")
        if "f.out_sum_30m_inc" in facts_used:
            errors.append("Rule says current event is excluded, so use 'f.out_sum_30m' instead of 'f.out_sum_30m_inc'.")

    # 4. Enum casing/value catcher (skipped when text explicitly specifies a type mismatch)
    has_type_mismatch_phrase = "the number " in unquoted_low or "the string " in unquoted_low
    if not has_type_mismatch_phrase:
        for leaf in leaf_nodes:
            f = leaf["fact"]
            op = leaf["op"]
            val = leaf.get("value")
            allowed = _ENUM_FACT_VALUES.get(f)
            if allowed is None:
                continue
            if op in ("eq", "neq") and isinstance(val, str) and val not in allowed:
                errors.append(f"Enum fact '{f}' has invalid value {val!r}; must be one of {sorted(allowed)}.")
            elif op in ("in", "not_in") and isinstance(val, list):
                for elem in val:
                    if isinstance(elem, str) and elem not in allowed:
                        errors.append(f"Enum fact '{f}' list contains invalid value {elem!r}; must be one of {sorted(allowed)}.")

    # 5. neq vs not_in catcher
    has_none_of = "is none of" in unquoted_low
    has_neq_phrase = "is not equal to" in unquoted_low or "is something other than" in unquoted_low
    if has_none_of and not has_neq_phrase and "neq" in ops_used and "not_in" not in ops_used:
        errors.append("Rule text says 'is none of', which MUST use operator 'not_in' (not 'neq').")
    if has_neq_phrase and not has_none_of and "not_in" in ops_used and "neq" not in ops_used:
        errors.append("Rule text says 'is not equal to' / 'is something other than', which MUST use operator 'neq' (not 'not_in').")

    # 6. Type-mismatch preservation check ("the number <N>" -> strict int N; "the string \"<S>\"" -> str S)
    for num_str in re.findall(r"\bthe\s+number\s+(-?\d+)\b", unquoted_low):
        target_int = int(num_str)
        has_int = any(
            (is_strict_int(leaf.get("value")) and leaf.get("value") == target_int)
            or (
                isinstance(leaf.get("value"), list)
                and any(is_strict_int(x) and x == target_int for x in leaf["value"])
            )
            for leaf in leaf_nodes
        )
        if not has_int:
            errors.append(
                f"Rule text explicitly specifies 'the number {target_int}', so AST MUST hold integer {target_int} (not boolean/string)."
            )

    return errors


def apply_safe_regex_override(spec: dict[str, Any], rule_text: str) -> dict[str, Any]:
    """Override then/stop ONLY when regex unambiguously extracts valid values."""
    rx = extract_outcome_regex(rule_text)
    then = dict(spec.get("then") or {})
    if "decision" in rx:
        then["decision"] = rx["decision"]
    if "reason" in rx:
        then["reason"] = rx["reason"]
    if then.get("decision") == "DECLINE":
        then["freeze"] = bool(rx.get("freeze", False))
    else:
        then["freeze"] = False
    spec["then"] = then
    if "stop" in rx:
        spec["stop"] = rx["stop"]
    return spec


def _collect_facts_and_literals(cond: dict[str, Any], facts: set[str], lits: dict[str, set[Any]]) -> None:
    if "all" in cond:
        for c in cond["all"]:
            _collect_facts_and_literals(c, facts, lits)
    elif "any" in cond:
        for c in cond["any"]:
            _collect_facts_and_literals(c, facts, lits)
    elif "not" in cond:
        _collect_facts_and_literals(cond["not"], facts, lits)
    elif "fact" in cond:
        f = cond["fact"]
        facts.add(f)
        v = cond.get("value")
        bucket = lits.setdefault(f, set())
        if isinstance(v, list):
            for e in v:
                if isinstance(e, (str, int, bool)):
                    bucket.add(e)
        elif isinstance(v, (str, int, bool)):
            bucket.add(v)


def asts_semantically_equal(cond_a: dict[str, Any], cond_b: dict[str, Any]) -> bool:
    """Fast randomized equivalence check on two condition ASTs."""
    if cond_a == cond_b:
        return True
    facts: set[str] = set()
    lits: dict[str, set[Any]] = {}
    _collect_facts_and_literals(cond_a, facts, lits)
    _collect_facts_and_literals(cond_b, facts, lits)

    rng = random.Random(42)
    for _ in range(200):
        env: dict[str, Any] = {}
        for f in facts:
            if f.startswith("unknown."):
                env[f] = None
                continue
            pool: list[Any] = [None, True, False, 0, 1, 10, 100, 50000, "", "BD", "OTHER"]
            for lv in lits.get(f, ()):
                pool.append(lv)
                if is_strict_int(lv):
                    pool.extend([lv - 1, lv + 1])
            env[f] = rng.choice(pool)
        if eval_condition(cond_a, env.get) != eval_condition(cond_b, env.get):
            return False
    return True


# =============================================================================
# Stage B: Complete System Prompt with Full Keyword Table & Disambiguation Matrix
# =============================================================================
SYSTEM_PROMPT = """You are an exact compiler that translates spoken English bank fraud rules into a strict JSON AST.
Return ONLY a single JSON object with keys: "when", "then", "stop". No markdown, no commentary.

OUTPUT SCHEMA:
{
  "when": <condition>,
  "then": {
    "decision": "APPROVE" | "HOLD" | "DECLINE",
    "reason": "ACCOUNT_TAKEOVER" | "MULE_ACTIVITY" | "SOCIAL_ENGINEERING_SCAM" | "CARD_TESTING" | "DORMANT_REACTIVATION" | "NONE",
    "freeze": true | false
  },
  "stop": true | false
}

CONDITION FORMS (at most 5 levels of nesting):
- Leaf: { "fact": "<keyword>", "op": "<operator>", "value": <value> }
- All:  { "all": [ <condition>, ... ] }  (empty all is always true)
- Any:  { "any": [ <condition>, ... ] }  (empty any is always false)
- Not:  { "not": <condition> }

OPERATORS & STRICT RULES:
- "eq", "neq": exact equality/inequality. "is not equal to" / "is something other than" -> "neq" (NEVER "not_in").
- "gt", "gte", "lt", "lte": integer comparisons.
  * "X or more", "at least X" -> "gte"
  * "X or less", "no more than X" -> "lte"
  * "more than X" -> "gt"
  * "less than X" -> "lt"
- "in", "not_in": value is an array. "is one of" -> "in"; "is none of" (even for a 1-element list like 'is none of these: "BD"') -> "not_in".
- "contains_any": value is an array of strings ("contains any of these, ignoring case: ...").
- "is_missing": value is true ("is missing or null").
- "it is not the case that ..." -> { "not": <condition> }.
- Preserve exact double-quoted strings (including case, spacing, and Bangla characters).
- Preserve explicit type mismatches: "the number 1" -> integer 1 (NOT true); "the string \"7000\"" -> string "7000" (NOT 7000).
- Enum plain words:
  * rails: NPSB, BEFTN, RTGS, INTERNAL
  * segments: STUDENT, SALARIED, BUSINESS, ELDERLY, EXPAT_FAMILY, GENERAL
  * age_band: "18-25", "26-35", "36-45", "46-59", "60+" ("aged 60 or more" -> "60+")
  * entry_mode: ONLINE, POS
  * verdict: FRAUD, LEGIT
  * event types: LOGIN, DEVICE_CHANGE, SIM_SWAP, PASSWORD_RESET, BENEFICIARY_ADD, TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY, SALARY_CREDIT, REMITTANCE_IN, ANALYST_VERDICT
- Outcome words:
  * "approve" -> APPROVE, "hold" -> HOLD, "decline" -> DECLINE
  * "freeze the account" -> freeze: true (ONLY on DECLINE; otherwise false)
  * "don't check any further rules" -> stop: true; "keep checking the rest" -> stop: false

CRITICAL UNDEFINED FACT PROTOCOL:
If the rule text mentions ANY concept or time window NOT in the keyword table below (for example: "risk score", "failed logins in the 15 minutes before", "outgoing payments in the 45 minutes before"), DO NOT map it to a nearby feature! You MUST emit "fact": "unknown.<descriptive_slug>" (e.g., "unknown.risk_score", "unknown.failed_logins_15m").

COMPLETE KEYWORD TABLE:

1. EVENT FIELDS (36):
event.type, event.amount, event.account_id, event.customer.id, event.customer.segment, event.customer.age_band, event.customer.account_age_days, event.customer.last_active_days, event.customer.avg_monthly_out, event.customer.home_geo, event.geo, event.device_id, event.rail, event.memo, event.counterparty.account_id, event.counterparty.bank, event.counterparty.name, event.counterparty.first_seen, event.agent_id, event.card_id, event.merchant.id, event.merchant.category, event.merchant.country, event.entry_mode, event.biller_category, event.source, event.source_country, event.success, event.old_device_id, event.new_device_id, event.method, event.beneficiary.account_id, event.beneficiary.bank, event.beneficiary.name, event.ref_seq, event.verdict

2. BUILT-IN FACTS (8):
- account.balance: available balance of account_id just before this event
- txn.hour: Dhaka hour 0-23 when event happened
- txn.geo_is_home: whether geo equals customer.home_geo (boolean)
- txn.amount_pct_of_monthly_avg: floor(amount * 100 / max(1, avg_monthly_out))
- counterparty.is_new: whether transfer is to a payee never paid before (first_seen is null) (boolean). ALWAYS use counterparty.is_new (NOT event.counterparty.first_seen is_missing) when text says "payee they have never paid before" / "new payee"!
- counterparty.first_seen_days: days ago (Dhaka calendar) customer first paid this payee
- counterparty.confirmed_fraud: whether analysts confirmed this payee as a fraudster (boolean)
- counterparty.mins_since_beneficiary_add: full minutes since customer last added this payee as beneficiary

3. FEATURES (49) — PAY EXTREME ATTENTION TO EXACT NAMES, KEYS, WINDOWS, AND INCLUDE-CURRENT:
ONLY THESE 6 FEATURES INCLUDE THE CURRENT EVENT ("including this one" / "this event also counts"):
  * f.agents_90m: distinct event.agent_id among MFS_CASHOUT of same account_id in 90m [INCLUDES CURRENT]
  * f.card_max_120m: largest event.amount among CARD_TXN of same card_id in 120m [INCLUDES CURRENT]
  * f.cp_senders_30m: distinct event.account_id among TRANSFER of same counterparty.account_id in 30m [INCLUDES CURRENT]
  * f.out_sum_30m_inc: sum of event.amount over outgoing payments (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of same account_id in 30m [INCLUDES CURRENT]
  * f.senders_15m: distinct event.account_id among TRANSFER of same counterparty.account_id in 15m [INCLUDES CURRENT]
  * f.senders_to_cp_60m: distinct event.account_id among TRANSFER of same counterparty.account_id in 60m [INCLUDES CURRENT]

ALL OTHER 43 FEATURES EXCLUDE THE CURRENT EVENT ("earlier ... before this one"):
  * f.bills_20m: count of earlier BILL_PAY of same account_id in 20m
  * f.card_cnt_5m: count of earlier CARD_TXN of same card_id in 5m
  * f.card_count_10m: count of earlier CARD_TXN of same card_id in 10m
  * f.card_txn_15m: count of earlier CARD_TXN of same card_id in 15m
  * f.card_30m: count of earlier CARD_TXN of same card_id in 30m
  * f.card_max_30m: max event.amount of earlier CARD_TXN of same card_id in 30m
  * f.small_card_10m: count of earlier CARD_TXN of same card_id with amount <= 100 in 10m
  * f.cash_count_60m: count of earlier MFS_CASHOUT of same customer.id in 60m
  * f.cashouts_10m: count of earlier MFS_CASHOUT of same account_id in 10m
  * f.cash_max_45m: max event.amount of earlier MFS_CASHOUT of same account_id in 45m
  * f.cust_amt_60m: sum of event.amount over earlier TRANSFER or LOGIN of same customer.id in 60m
  * f.dev_big_60m: count of earlier TRANSFER or MFS_CASHOUT of same device_id with amount >= 10000 in 60m
  * f.dev_fail_30m: count of earlier failed LOGIN (success=false) of same device_id in 30m
  * f.dev_people_60m: distinct event.customer.id among earlier LOGIN or TRANSFER of same device_id in 60m
  * f.devices_60m: distinct event.device_id among earlier LOGIN of same customer.id in 60m
  * f.failed_25m: count of earlier failed LOGIN of same customer.id in 25m
  * f.failed_logins_20m, f.failed_logins_30m, f.failed_logins_45m, f.failed_logins_60m: count of earlier failed LOGIN of same customer.id in 20/30/45/60m (NO OTHER WINDOWS!)
  * f.last_memo: event.memo of latest earlier TRANSFER of same account_id
  * f.last_out_memo: event.memo of latest earlier TRANSFER or MFS_CASHOUT of same account_id
  * f.last_reset_method: event.method of latest earlier PASSWORD_RESET of same customer.id
  * f.new_device: event.new_device_id of latest earlier DEVICE_CHANGE of same customer.id
  * f.mins_since_device_change: whole minutes since latest earlier DEVICE_CHANGE of same customer.id
  * f.mins_since_fail: whole minutes since latest earlier failed LOGIN of same customer.id
  * f.mins_since_login: whole minutes since latest earlier successful LOGIN of same customer.id
  * f.mins_since_out: whole minutes since latest earlier outgoing payment (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of same account_id
  * f.mins_since_reset: whole minutes since latest earlier PASSWORD_RESET of same customer.id
  * f.mins_since_sim_swap: whole minutes since latest earlier SIM_SWAP of same customer.id
  * f.out_count_10m, f.out_count_15m, f.out_count_20m, f.out_count_25m, f.out_count_30m: count of earlier outgoing payments (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of same account_id in 10/15/20/25/30m
  * f.out_cnt_60m: count of earlier outgoing payments (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY) of same account_id in 60m (NOTE: spelled out_cnt_60m, NOT out_count_60m!)
  * f.out_new_sum_90m: sum of event.amount over earlier TRANSFER of same account_id where counterparty.first_seen is missing/null in 90m
  * f.out_sum_15m, f.out_sum_30m, f.out_sum_60m, f.out_sum_90m: sum of event.amount over earlier outgoing payments of same account_id in 15/30/60/90m [EXCLUDES CURRENT]
  * f.payers_60m: distinct event.account_id among earlier TRANSFER of same counterparty.account_id in 60m [EXCLUDES CURRENT]
  * f.tr_max_60m: max event.amount among earlier TRANSFER of same account_id in 60m

DISAMBIGUATION MATRIX (NEVER CONFUSE THESE PAIRS):
- f.payers_60m (EXCLUDES current) vs f.senders_to_cp_60m (INCLUDES current)
- f.out_sum_30m (EXCLUDES current) vs f.out_sum_30m_inc (INCLUDES current)
- f.out_cnt_60m (60m) vs f.out_count_{10,15,20,25,30}m
- f.failed_25m (25m) vs f.failed_logins_{20,30,45,60}m
- f.cash_count_60m (same customer) vs f.cashouts_10m / f.cash_max_45m (same account)

WORKED EXAMPLES:
Example 1:
Input: "Decline it as an account takeover and freeze the account when three things come together: the customer's latest SIM swap was 60 minutes ago or less, it's a transfer to a payee this customer has never paid before, and either the amount is at least 50000 Taka or this account already made at least 1 outgoing payment (a transfer, MFS cash-out, card payment or bill payment) in the 10 minutes before this one. Once that matches, don't check any further rules."
Output:
{"when":{"all":[{"fact":"f.mins_since_sim_swap","op":"lte","value":60},{"fact":"counterparty.is_new","op":"eq","value":true},{"any":[{"fact":"event.amount","op":"gte","value":50000},{"fact":"f.out_count_10m","op":"gte","value":1}]}]},"then":{"decision":"DECLINE","reason":"ACCOUNT_TAKEOVER","freeze":true},"stop":true}

Example 2:
Input: "If the customer has failed to log in 2 or more times in the 45 minutes before this event, and their SIM was swapped 60 minutes ago or less, hold it for the analysts as an account takeover, and keep checking the rest."
Output:
{"when":{"all":[{"fact":"f.failed_logins_45m","op":"gte","value":2},{"fact":"f.mins_since_sim_swap","op":"lte","value":60}]},"then":{"decision":"HOLD","reason":"ACCOUNT_TAKEOVER","freeze":false},"stop":false}
"""


class GeminiRuleCompiler:
    def __init__(
        self,
        api_key: str | None = None,
        primary_model: str = "gemini-3.5-flash",
        backup_model: str = "gemini-3.8-flash",
        cache_path: str | Path | None = None,
        max_concurrency: int = 15,
    ) -> None:
        key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not key:
            raise ValueError("GEMINI_API_KEY is required for GeminiRuleCompiler")
        self.client = genai.Client(api_key=key)
        self.primary_model = primary_model
        self.backup_model = backup_model
        default_cache = os.environ.get("COMPILE_CACHE_PATH") or str(
            Path(tempfile.gettempdir()) / "night_watch_compile_cache.json"
        )
        self.cache_path = Path(cache_path) if cache_path is not None else Path(default_cache)
        self.max_concurrency = max_concurrency
        self._semaphores: dict[int, asyncio.Semaphore] = {}
        self._in_flight: dict[tuple[int, str], asyncio.Task[dict[str, Any]]] = {}
        self._cache: dict[str, dict[str, Any]] = self._load_cache()

    def _get_semaphore(self) -> asyncio.Semaphore:
        loop_id = id(asyncio.get_running_loop())
        sem = self._semaphores.get(loop_id)
        if sem is None:
            sem = asyncio.Semaphore(self.max_concurrency)
            self._semaphores[loop_id] = sem
        return sem

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if not self.cache_path.exists():
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_cache(self) -> None:
        try:
            tmp = self.cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._cache, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, self.cache_path)
        except Exception:
            pass

    async def _call_gemini(
        self,
        user_prompt: str,
        model: str,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        sem = self._get_semaphore()
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                async with sem:
                    resp = await asyncio.to_thread(
                        self.client.models.generate_content,
                        model=model,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=SYSTEM_PROMPT,
                            temperature=temperature,
                            response_mime_type="application/json",
                            thinking_config=types.ThinkingConfig(thinking_budget=0),
                        ),
                    )
                raw_text = (resp.text or "").strip()
                if raw_text.startswith("```"):
                    raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.S)
                return json.loads(raw_text)
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    await asyncio.sleep(0.4)
        assert last_exc is not None
        raise last_exc

    async def _compile_single_rule_text(self, rule_text: str) -> dict[str, Any]:
        key = _sha256_text(rule_text)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        # Single-flight deduplication across concurrent sessions sharing the same rule text
        flight_key = (id(asyncio.get_running_loop()), key)
        existing_task = self._in_flight.get(flight_key)
        if existing_task is not None:
            return await asyncio.shield(existing_task)

        task = asyncio.create_task(self._compile_single_rule_text_uncached(rule_text, key))
        self._in_flight[flight_key] = task
        try:
            return await asyncio.shield(task)
        finally:
            if self._in_flight.get(flight_key) is task:
                self._in_flight.pop(flight_key, None)

    async def _compile_single_rule_text_uncached(self, rule_text: str, key: str) -> dict[str, Any]:
        user_prompt = f"Compile this bank fraud rule text into the exact JSON AST:\n\n{rule_text}"
        complex_rule = is_complex_rule_text(rule_text)

        if complex_rule:
            # Fire 2 parallel samples upfront for complex rules (same wall-clock latency as 1!)
            r1, r2 = await asyncio.gather(
                self._safe_sample(user_prompt, self.primary_model, 0.0),
                self._safe_sample(user_prompt, self.primary_model, 0.15),
            )
            spec = await self._resolve_pair(r1, r2, rule_text, user_prompt)
        else:
            spec = await self._safe_sample(user_prompt, self.primary_model, 0.0)
            if spec is not None:
                spec = apply_safe_regex_override(spec, rule_text)
                errs = verify_compiled_rule(spec, rule_text)
                if errs:
                    repaired = await self._repair(rule_text, spec, errs)
                    if repaired is not None:
                        spec = repaired
            else:
                spec = await self._safe_sample(user_prompt, self.backup_model, 0.0)
                if spec is not None:
                    spec = apply_safe_regex_override(spec, rule_text)

        if spec is None:
            raise CompilationError("Failed to compile rule text after retries")

        spec = apply_safe_regex_override(spec, rule_text)
        if not verify_compiled_rule(spec, rule_text):
            self._cache[key] = spec
            self._save_cache()
        return spec

    async def _safe_sample(
        self, user_prompt: str, model: str, temperature: float
    ) -> dict[str, Any] | None:
        try:
            return await self._call_gemini(user_prompt, model=model, temperature=temperature)
        except Exception:
            return None

    async def _repair(
        self, rule_text: str, bad_spec: dict[str, Any] | None, errs: list[str]
    ) -> dict[str, Any] | None:
        repair_prompt = (
            f"Rule text:\n{rule_text}\n\n"
            f"Previous JSON output:\n{json.dumps(bad_spec, ensure_ascii=False)}\n\n"
            f"Verification errors that MUST be fixed:\n"
            + "\n".join(f"- {e}" for e in errs)
            + "\n\nReturn the corrected JSON AST."
        )
        for model in (self.primary_model, self.backup_model):
            cand = await self._safe_sample(repair_prompt, model, 0.0)
            if cand is not None:
                cand = apply_safe_regex_override(cand, rule_text)
                if not verify_compiled_rule(cand, rule_text):
                    return cand
        return bad_spec

    async def _resolve_pair(
        self,
        r1: dict[str, Any] | None,
        r2: dict[str, Any] | None,
        rule_text: str,
        user_prompt: str,
    ) -> dict[str, Any] | None:
        cands: list[tuple[dict[str, Any], list[str]]] = []
        for r in (r1, r2):
            if r is not None:
                r = apply_safe_regex_override(r, rule_text)
                cands.append((r, verify_compiled_rule(r, rule_text)))

        valid = [c for c, errs in cands if not errs]
        if len(valid) == 2:
            if asts_semantically_equal(valid[0]["when"], valid[1]["when"]):
                return valid[0]
            # Disagreement on complex rule -> 3rd tie-breaker on backup model
            tie = await self._safe_sample(user_prompt, self.backup_model, 0.0)
            if tie is not None:
                tie = apply_safe_regex_override(tie, rule_text)
                if not verify_compiled_rule(tie, rule_text):
                    if asts_semantically_equal(tie["when"], valid[1]["when"]):
                        return valid[1]
                    return tie
            return valid[0]
        if len(valid) == 1:
            return valid[0]

        # Neither passed cleanly -> repair the better one
        best = cands[0][0] if cands else None
        errs = cands[0][1] if cands else ["Empty response from primary model"]
        return await self._repair(rule_text, best, errs)

    async def compile_ruleset(self, raw_ruleset: dict[str, Any]) -> CompiledRuleset:
        version = raw_ruleset.get("version", "unknown")
        default = raw_ruleset.get("default", {"decision": "APPROVE", "reason": "NONE"})
        enabled_raw = [r for r in raw_ruleset.get("rules", []) if r.get("enabled", True)]

        if not enabled_raw:
            return CompiledRuleset(
                version=version,
                default_decision=default["decision"],
                default_reason=default["reason"],
                rules=[],
            )

        compiled_specs = await asyncio.gather(
            *(self._compile_single_rule_text(r["text"]) for r in enabled_raw)
        )

        compiled_rules: list[CompiledRule] = []
        for r, spec in zip(enabled_raw, compiled_specs):
            then = spec["then"]
            compiled_rules.append(
                CompiledRule(
                    id=r["id"],
                    priority=r["priority"],
                    enabled=True,
                    when=spec["when"],
                    decision=then["decision"],
                    reason=then["reason"],
                    freeze=bool(then.get("freeze", False)),
                    stop=bool(spec["stop"]),
                )
            )

        return CompiledRuleset(
            version=version,
            default_decision=default["decision"],
            default_reason=default["reason"],
            rules=compiled_rules,
        )

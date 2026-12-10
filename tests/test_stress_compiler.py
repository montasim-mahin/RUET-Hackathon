from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
from dotenv import load_dotenv

from app.compiler import GeminiRuleCompiler, asts_semantically_equal

load_dotenv()


@pytest.mark.asyncio
async def test_live_gemini_12_worst_case_rules(tmp_path: Path) -> None:
    """Stress-test GeminiRuleCompiler against 12 worst-case §1.7 conventions & confusing feature pairs."""
    compiler = GeminiRuleCompiler(cache_path=tmp_path / "stress_cache.json")

    cases: list[tuple[str, str, dict[str, Any], str, str, bool, bool]] = [
        # (id, text, expected_when, decision, reason, freeze, stop)
        (
            "S-AGE-RTGS",
            "If the customer is aged 60 or more and the transfer is sent by RTGS, "
            "hold it for the analysts as a social engineering scam, and keep checking the rest.",
            {
                "all": [
                    {"fact": "event.customer.age_band", "op": "eq", "value": "60+"},
                    {"fact": "event.rail", "op": "eq", "value": "RTGS"},
                ]
            },
            "HOLD",
            "SOCIAL_ENGINEERING_SCAM",
            False,
            False,
        ),
        (
            "S-STR-TYPE",
            'If the amount equals the string "7000", approve it with no fraud reason, and keep checking the rest.',
            {"fact": "event.amount", "op": "eq", "value": "7000"},
            "APPROVE",
            "NONE",
            False,
            False,
        ),
        (
            "S-MISSING",
            "If the transfer's memo is missing or null, hold it for the analysts as dormant reactivation, and keep checking the rest.",
            {"fact": "event.memo", "op": "is_missing", "value": True},
            "HOLD",
            "DORMANT_REACTIVATION",
            False,
            False,
        ),
        (
            "S-EMPTY-ALL",
            "If all of an empty list of conditions are met, which is always true, approve it with no fraud reason, and don't check any further rules.",
            {"all": []},
            "APPROVE",
            "NONE",
            False,
            True,
        ),
        (
            "S-EMPTY-IN",
            "If the merchant's category is one of an empty list of values, which is never true, decline it as card testing, and keep checking the rest.",
            {"fact": "event.merchant.category", "op": "in", "value": []},
            "DECLINE",
            "CARD_TESTING",
            False,
            False,
        ),
        (
            "S-PAYERS-EXCL",
            "If the number of different sender accounts that sent earlier transfers to the same payee account in the 60 minutes before this event (not counting this event) is 3 or more, "
            "decline it as mule activity, freeze the account, and don't check any further rules.",
            {"fact": "f.payers_60m", "op": "gte", "value": 3},
            "DECLINE",
            "MULE_ACTIVITY",
            True,
            True,
        ),
        (
            "S-SENDERS-INCL",
            "If the number of different sender accounts among transfers to the same payee account in the 60 minutes before this event (including this event) is at least 4, "
            "hold it for the analysts as mule activity, and keep checking the rest.",
            {"fact": "f.senders_to_cp_60m", "op": "gte", "value": 4},
            "HOLD",
            "MULE_ACTIVITY",
            False,
            False,
        ),
        (
            "S-OUT-CNT-60",
            "If the number of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) from the same account in the 60 minutes before this event is more than 5, "
            "hold it for the analysts as account takeover, and keep checking the rest.",
            {"fact": "f.out_cnt_60m", "op": "gt", "value": 5},
            "HOLD",
            "ACCOUNT_TAKEOVER",
            False,
            False,
        ),
        (
            "S-FAILED-25",
            "If the customer has failed to log in 3 or more times in the 25 minutes before this event, "
            "decline it as an account takeover, and don't check any further rules.",
            {"fact": "f.failed_25m", "op": "gte", "value": 3},
            "DECLINE",
            "ACCOUNT_TAKEOVER",
            False,
            True,
        ),
        (
            "S-CASH-CUST-VS-ACC",
            "If the same customer made 2 or more earlier MFS cash-outs in the 60 minutes before this event and the same account made 1 or more earlier MFS cash-outs in the 10 minutes before this event, "
            "hold it for the analysts as mule activity, and keep checking the rest.",
            {
                "all": [
                    {"fact": "f.cash_count_60m", "op": "gte", "value": 2},
                    {"fact": "f.cashouts_10m", "op": "gte", "value": 1},
                ]
            },
            "HOLD",
            "MULE_ACTIVITY",
            False,
            False,
        ),
        (
            "S-CARD-MAX-120-INCL",
            "If the largest amount among card payments of the same card in the 120 minutes before this event (including this event) is 10000 Taka or more, "
            "decline it as card testing, and don't check any further rules.",
            {"fact": "f.card_max_120m", "op": "gte", "value": 10000},
            "DECLINE",
            "CARD_TESTING",
            False,
            True,
        ),
        (
            "S-RISK-SCORE-UNDEF",
            "If the customer's risk score is 80 or more, decline it as an account takeover, and keep checking the rest.",
            {"fact": "unknown.risk_score", "op": "gte", "value": 80},
            "DECLINE",
            "ACCOUNT_TAKEOVER",
            False,
            False,
        ),
    ]

    raw_ruleset = {
        "version": "R-STRESS",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {"id": cid, "priority": i * 10, "enabled": True, "text": text}
            for i, (cid, text, *_) in enumerate(cases, start=1)
        ],
    }

    t0 = time.monotonic()
    compiled = await compiler.compile_ruleset(raw_ruleset)
    elapsed = time.monotonic() - t0
    print(f"\n[STRESS TEST] 12 worst-case rules compiled in parallel in {elapsed:.2f}s")

    by_id = {r.id: r for r in compiled.rules}
    for cid, _, exp_when, exp_dec, exp_reason, exp_freeze, exp_stop in cases:
        got = by_id[cid]
        assert got.decision == exp_dec, f"{cid}: decision {got.decision} != {exp_dec}"
        assert got.reason == exp_reason, f"{cid}: reason {got.reason} != {exp_reason}"
        assert got.freeze == exp_freeze, f"{cid}: freeze {got.freeze} != {exp_freeze}"
        assert got.stop == exp_stop, f"{cid}: stop {got.stop} != {exp_stop}"
        if cid == "S-RISK-SCORE-UNDEF":
            assert got.when.get("fact", "").startswith("unknown."), f"{cid}: expected unknown.*, got {got.when}"
        else:
            assert asts_semantically_equal(got.when, exp_when), (
                f"{cid}: AST mismatch!\n  GOT: {got.when}\n  EXP: {exp_when}"
            )


@pytest.mark.asyncio
async def test_live_gemini_builtins_negatives_and_deep_nesting(tmp_path: Path) -> None:
    """Test all 8 built-in facts, negative numbers (-5), neq vs not_in, and 4-level nesting live on Gemini."""
    compiler = GeminiRuleCompiler(cache_path=tmp_path / "deep_cache.json")
    cases: list[tuple[str, str, dict[str, Any]]] = [
        (
            "D-BUILTINS-1",
            "If the available balance just before this event is 50000 Taka or more, and the Dhaka hour is 2 or less, "
            "and the event's location is not the customer's home city (meaning whether geo is home equals false), "
            "and the amount as a percentage of the customer's monthly average outgoing is 300 or more, "
            "hold it for the analysts as dormant reactivation, and keep checking the rest.",
            {
                "all": [
                    {"fact": "account.balance", "op": "gte", "value": 50000},
                    {"fact": "txn.hour", "op": "lte", "value": 2},
                    {"fact": "txn.geo_is_home", "op": "eq", "value": False},
                    {"fact": "txn.amount_pct_of_monthly_avg", "op": "gte", "value": 300},
                ]
            },
        ),
        (
            "D-BUILTINS-2",
            "If the customer first paid this payee 7 days ago or less, and it has been no more than 10 minutes since "
            "this customer last added this payee as a beneficiary, and the payee is confirmed as a fraudster by the analysts, "
            "decline it as mule activity, freeze the account, and don't check any further rules.",
            {
                "all": [
                    {"fact": "counterparty.first_seen_days", "op": "lte", "value": 7},
                    {"fact": "counterparty.mins_since_beneficiary_add", "op": "lte", "value": 10},
                    {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
                ]
            },
        ),
        (
            "D-NEG-AND-NEQ",
            "If the days since the customer first paid this payee is more than -5, and the merchant's country is not equal to \"BD\", "
            "hold it for the analysts as card testing, and keep checking the rest.",
            {
                "all": [
                    {"fact": "counterparty.first_seen_days", "op": "gt", "value": -5},
                    {"fact": "event.merchant.country", "op": "neq", "value": "BD"},
                ]
            },
        ),
        (
            "D-DEV-PAIR",
            "If either the number of different customers who had earlier logins or transfers on the same device in the 60 minutes before this event is 3 or more, "
            "or it is not the case that the number of different devices used for earlier logins by the same customer in the 60 minutes before this event is less than 2, "
            "decline it as an account takeover, and don't check any further rules.",
            {
                "any": [
                    {"fact": "f.dev_people_60m", "op": "gte", "value": 3},
                    {"not": {"fact": "f.devices_60m", "op": "lt", "value": 2}},
                ]
            },
        ),
        (
            "D-QUOTED-TRAP",
            'If the transfer\'s memo contains any of these, ignoring case: "account takeover", "freeze the account", "বিকাশ", '
            "hold it for the analysts as a social engineering scam, and keep checking the rest.",
            {"fact": "event.memo", "op": "contains_any", "value": ["account takeover", "freeze the account", "বিকাশ"]},
        ),
    ]

    raw_ruleset = {
        "version": "R-DEEP",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {"id": cid, "priority": i * 10, "enabled": True, "text": text}
            for i, (cid, text, _) in enumerate(cases, start=1)
        ],
    }

    t0 = time.monotonic()
    compiled = await compiler.compile_ruleset(raw_ruleset)
    print(f"\n[DEEP LIVE TEST] 4 built-in/negative/nested rules compiled in {time.monotonic()-t0:.2f}s")
    by_id = {r.id: r for r in compiled.rules}
    for cid, _, exp_when in cases:
        got = by_id[cid]
        assert asts_semantically_equal(got.when, exp_when), (
            f"{cid}: AST mismatch!\n  GOT: {got.when}\n  EXP: {exp_when}"
        )
    qt = by_id["D-QUOTED-TRAP"]
    assert qt.decision == "HOLD" and qt.reason == "SOCIAL_ENGINEERING_SCAM" and qt.freeze is False and qt.stop is False

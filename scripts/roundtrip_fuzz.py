"""25-Rule Unseen Round-Trip Fuzz Benchmark for Night Watch Rule Compiler.

1. Takes 25 diverse ground-truth compiled rules covering nearly all 49 features, 8 built-ins,
   operators, nesting, Bangla strings, type mismatches, empty lists, and undefined facts.
2. Uses gemini-3.8-flash as a "Risk Desk Speaker" following Rule Language §1.7 to paraphrase
   each JSON rule into fresh, varied natural English (never using code names).
3. Compiles each unseen English text cold via our GeminiRuleCompiler.
4. Verifies exact outcome (decision, reason, freeze, stop), 200-vector semantic equivalence of
   `when`, AND exact referenced built-in/feature fact set (for `facts` grading!).
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
from google import genai
from google.genai import types

from app.compiler import GeminiRuleCompiler, SYSTEM_PROMPT, asts_semantically_equal
from app.evaluator import collect_referenced_facts
from app.features import BUILTIN_FACT_KEYWORDS, FEATURE_KEYWORDS

load_dotenv()

SPEAKER_PROMPT = """You are the Byte City Bank Risk Desk speaking fraud rules out loud in natural English, strictly following Rule Language §1.7:
- NEVER use code names (no f.*, no event.*, no account.balance, no rule ids). Describe every fact by its exact meaning from the keyword table, including exact window minutes and whether the current event counts (if it includes the current event, explicitly say "including this event" / "including this one"; if it excludes the current event, say "earlier ... before this event" / "not counting this one").
- Outgoing payments are ALWAYS said with all four kinds: "(transfers, MFS cash-outs, card payments or bill payments)".
- Numbers in exact digits (50000, 60, -5), never spelled out or abbreviated.
- Open text values (memo words, categories, places, reset methods, etc.) in exact double quotes.
- Boundaries: gte="X or more"/"at least X", lte="X or less"/"no more than X", gt="more than X", lt="less than X".
- neq="is not equal to", not="it is not the case that ...", is_missing="is missing or null".
- Lists: "is one of", "is none of" (even for 1 element), contains_any="contains any of these, ignoring case: ...".
- Type mismatches: explicitly name the type ("the number 1", "the string \"7000\"").
- Outcome ALWAYS complete with exact words: approve it / hold it (for the analysts) / decline it; reason ("as an account takeover", "as mule activity", "as a social engineering scam", "as card testing", "as a dormant reactivation", "with no fraud reason"); if freeze=true say "and freeze the account"; stop=true say "and don't check any further rules", stop=false say "and keep checking the rest".
- Vary your phrasing naturally (sometimes outcome first, sometimes outcome last, 1 or 2 sentences).
Return ONLY a JSON object {"texts": ["...", ...]} matching the input rules list order.
"""

GROUND_TRUTH_RULES: list[dict[str, Any]] = [
    # 1. f.agents_90m (incl) + f.cashouts_10m
    {
        "id": "F-01",
        "when": {"all": [{"fact": "f.agents_90m", "op": "gte", "value": 3}, {"fact": "f.cashouts_10m", "op": "gte", "value": 2}]},
        "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
        "stop": False,
    },
    # 2. f.bills_20m + event.biller_category
    {
        "id": "F-02",
        "when": {"all": [{"fact": "f.bills_20m", "op": "gt", "value": 4}, {"fact": "event.biller_category", "op": "eq", "value": "ELECTRICITY"}]},
        "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
        "stop": False,
    },
    # 3. f.card_cnt_5m + f.small_card_10m
    {
        "id": "F-03",
        "when": {"all": [{"fact": "f.card_cnt_5m", "op": "gte", "value": 3}, {"fact": "f.small_card_10m", "op": "gte", "value": 2}]},
        "then": {"decision": "DECLINE", "reason": "CARD_TESTING", "freeze": True},
        "stop": True,
    },
    # 4. f.card_count_10m + f.card_txn_15m + f.card_30m
    {
        "id": "F-04",
        "when": {"any": [{"fact": "f.card_count_10m", "op": "gte", "value": 5}, {"fact": "f.card_txn_15m", "op": "gte", "value": 7}, {"fact": "f.card_30m", "op": "gte", "value": 10}]},
        "then": {"decision": "DECLINE", "reason": "CARD_TESTING", "freeze": False},
        "stop": True,
    },
    # 5. f.card_max_120m (incl) vs f.card_max_30m (excl)
    {
        "id": "F-05",
        "when": {"all": [{"fact": "f.card_max_120m", "op": "gte", "value": 20000}, {"fact": "f.card_max_30m", "op": "lte", "value": 500}]},
        "then": {"decision": "HOLD", "reason": "CARD_TESTING", "freeze": False},
        "stop": False,
    },
    # 6. f.cash_count_60m (customer) + f.cash_max_45m (account)
    {
        "id": "F-06",
        "when": {"all": [{"fact": "f.cash_count_60m", "op": "gte", "value": 3}, {"fact": "f.cash_max_45m", "op": "gt", "value": 15000}]},
        "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": True},
        "stop": True,
    },
    # 7. f.cp_senders_30m (incl) + f.senders_15m (incl)
    {
        "id": "F-07",
        "when": {"any": [{"fact": "f.cp_senders_30m", "op": "gte", "value": 4}, {"fact": "f.senders_15m", "op": "gte", "value": 3}]},
        "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
        "stop": False,
    },
    # 8. f.payers_60m (excl) vs f.senders_to_cp_60m (incl)
    {
        "id": "F-08",
        "when": {"all": [{"fact": "f.payers_60m", "op": "gte", "value": 2}, {"fact": "f.senders_to_cp_60m", "op": "gte", "value": 3}]},
        "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": False},
        "stop": True,
    },
    # 9. f.cust_amt_60m + f.tr_max_60m
    {
        "id": "F-09",
        "when": {"all": [{"fact": "f.cust_amt_60m", "op": "gte", "value": 100000}, {"fact": "f.tr_max_60m", "op": "gte", "value": 40000}]},
        "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
        "stop": False,
    },
    # 10. f.dev_big_60m + f.dev_fail_30m
    {
        "id": "F-10",
        "when": {"all": [{"fact": "f.dev_big_60m", "op": "gte", "value": 2}, {"fact": "f.dev_fail_30m", "op": "gte", "value": 3}]},
        "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
        "stop": True,
    },
    # 11. f.dev_people_60m + f.devices_60m
    {
        "id": "F-11",
        "when": {"any": [{"fact": "f.dev_people_60m", "op": "gte", "value": 3}, {"fact": "f.devices_60m", "op": "gte", "value": 4}]},
        "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
        "stop": False,
    },
    # 12. f.failed_25m + f.failed_logins_20m + f.failed_logins_60m
    {
        "id": "F-12",
        "when": {"any": [{"fact": "f.failed_25m", "op": "gte", "value": 3}, {"fact": "f.failed_logins_20m", "op": "gte", "value": 2}, {"fact": "f.failed_logins_60m", "op": "gte", "value": 5}]},
        "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
        "stop": False,
    },
    # 13. f.last_out_memo (Bangla contains_any) + f.last_reset_method
    {
        "id": "F-13",
        "when": {"all": [{"fact": "f.last_out_memo", "op": "contains_any", "value": ["টাকা", "urgent"]}, {"fact": "f.last_reset_method", "op": "eq", "value": "CALL_CENTER"}]},
        "then": {"decision": "HOLD", "reason": "SOCIAL_ENGINEERING_SCAM", "freeze": False},
        "stop": False,
    },
    # 14. f.mins_since_device_change + f.mins_since_reset + f.new_device is_missing
    {
        "id": "F-14",
        "when": {"all": [{"fact": "f.mins_since_device_change", "op": "lte", "value": 30}, {"fact": "f.mins_since_reset", "op": "lte", "value": 45}, {"not": {"fact": "f.new_device", "op": "is_missing", "value": True}}]},
        "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True},
        "stop": True,
    },
    # 15. f.mins_since_fail + f.mins_since_login + f.mins_since_out
    {
        "id": "F-15",
        "when": {"all": [{"fact": "f.mins_since_fail", "op": "lte", "value": 10}, {"fact": "f.mins_since_login", "op": "lte", "value": 5}, {"fact": "f.mins_since_out", "op": "lte", "value": 2}]},
        "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
        "stop": False,
    },
    # 16. f.out_new_sum_90m + f.out_sum_30m_inc (incl) vs f.out_sum_30m (excl)
    {
        "id": "F-16",
        "when": {"all": [{"fact": "f.out_new_sum_90m", "op": "gte", "value": 30000}, {"fact": "f.out_sum_30m_inc", "op": "gte", "value": 50000}]},
        "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": False},
        "stop": True,
    },
    # 17. f.out_sum_15m + f.out_sum_90m + f.out_cnt_60m
    {
        "id": "F-17",
        "when": {"all": [{"fact": "f.out_sum_15m", "op": "gt", "value": 10000}, {"fact": "f.out_sum_90m", "op": "gte", "value": 80000}, {"fact": "f.out_cnt_60m", "op": "gte", "value": 6}]},
        "then": {"decision": "HOLD", "reason": "DORMANT_REACTIVATION", "freeze": False},
        "stop": False,
    },
    # 18. Built-ins: account.balance + txn.hour + txn.geo_is_home + txn.amount_pct_of_monthly_avg
    {
        "id": "F-18",
        "when": {"all": [{"fact": "account.balance", "op": "gte", "value": 100000}, {"fact": "txn.hour", "op": "lte", "value": 4}, {"fact": "txn.geo_is_home", "op": "eq", "value": False}, {"fact": "txn.amount_pct_of_monthly_avg", "op": "gte", "value": 250}]},
        "then": {"decision": "HOLD", "reason": "DORMANT_REACTIVATION", "freeze": False},
        "stop": False,
    },
    # 19. Built-ins: counterparty.first_seen_days + counterparty.mins_since_beneficiary_add + counterparty.confirmed_fraud
    {
        "id": "F-19",
        "when": {"all": [{"fact": "counterparty.first_seen_days", "op": "lte", "value": 3}, {"fact": "counterparty.mins_since_beneficiary_add", "op": "lte", "value": 15}, {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True}]},
        "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": True},
        "stop": True,
    },
    # 20. Enum values + 1-element not_in + neq
    {
        "id": "F-20",
        "when": {"all": [{"fact": "event.customer.segment", "op": "in", "value": ["ELDERLY", "EXPAT_FAMILY"]}, {"fact": "event.merchant.country", "op": "not_in", "value": ["BD"]}, {"fact": "event.entry_mode", "op": "neq", "value": "POS"}]},
        "then": {"decision": "HOLD", "reason": "SOCIAL_ENGINEERING_SCAM", "freeze": False},
        "stop": False,
    },
    # 21. Type mismatch: counterparty.is_new == 1
    {
        "id": "F-21",
        "when": {"fact": "counterparty.is_new", "op": "eq", "value": 1},
        "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": False},
        "stop": True,
    },
    # 22. Type mismatch: event.amount == "7000"
    {
        "id": "F-22",
        "when": {"fact": "event.amount", "op": "eq", "value": "7000"},
        "then": {"decision": "APPROVE", "reason": "NONE", "freeze": False},
        "stop": True,
    },
    # 23. Empty any + negative number
    {
        "id": "F-23",
        "when": {"any": [{"any": []}, {"fact": "counterparty.first_seen_days", "op": "lt", "value": -5}]},
        "then": {"decision": "APPROVE", "reason": "NONE", "freeze": False},
        "stop": False,
    },
    # 24. 4-level nesting: all -> not -> any -> all
    {
        "id": "F-24",
        "when": {
            "all": [
                {"fact": "event.rail", "op": "eq", "value": "RTGS"},
                {
                    "not": {
                        "any": [
                            {"fact": "event.customer.age_band", "op": "eq", "value": "18-25"},
                            {"all": [{"fact": "txn.geo_is_home", "op": "eq", "value": True}, {"fact": "event.amount", "op": "lt", "value": 5000}]},
                        ]
                    }
                },
            ]
        },
        "then": {"decision": "HOLD", "reason": "SOCIAL_ENGINEERING_SCAM", "freeze": False},
        "stop": False,
    },
    # 25. Undefined feature trap (unsupported 45m outgoing count)
    {
        "id": "F-25",
        "when": {"fact": "unknown.out_count_45m", "op": "gte", "value": 3},
        "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
        "stop": False,
    },
]


def _echo_fact_set(cond: dict[str, Any]) -> set[str]:
    refs: list[str] = []
    collect_referenced_facts(cond, refs)
    return {k for k in refs if k in BUILTIN_FACT_KEYWORDS or k in FEATURE_KEYWORDS}


async def main() -> None:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    print("Step 1: Generating 25 fresh paraphrased English rules via gemini-3.8-flash...")
    t0 = time.monotonic()
    resp = await asyncio.to_thread(
        client.models.generate_content,
        model="gemini-3.8-flash",
        contents=(
            "Reference keyword table:\n"
            + SYSTEM_PROMPT
            + "\n\nSpeak these 25 compiled rules in natural §1.7 English (note: F-25's unknown.out_count_45m should be spoken as "
            '"the number of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) from the same account in the 45 minutes before this event"):\n'
            + json.dumps(GROUND_TRUTH_RULES, ensure_ascii=False)
        ),
        config=types.GenerateContentConfig(
            system_instruction=SPEAKER_PROMPT,
            temperature=0.4,
            response_mime_type="application/json",
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )
    spoken_texts: list[str] = json.loads(resp.text)["texts"]
    assert len(spoken_texts) == len(GROUND_TRUTH_RULES)
    print(f"Generated 25 unseen English rules in {time.monotonic()-t0:.2f}s.\n")

    print("Step 2: Compiling all 25 unseen rules cold via our GeminiRuleCompiler...")
    with tempfile.TemporaryDirectory() as td:
        compiler = GeminiRuleCompiler(cache_path=Path(td) / "fuzz_cache.json")
        raw_ruleset = {
            "version": "R-FUZZ-25",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [
                {"id": gt["id"], "priority": i * 10, "enabled": True, "text": txt}
                for i, (gt, txt) in enumerate(zip(GROUND_TRUTH_RULES, spoken_texts), start=1)
            ],
        }
        t1 = time.monotonic()
        compiled = await compiler.compile_ruleset(raw_ruleset)
        compile_secs = time.monotonic() - t1

    by_id = {r.id: r for r in compiled.rules}
    passed = 0
    failures: list[str] = []

    for gt, txt in zip(GROUND_TRUTH_RULES, spoken_texts):
        rid = gt["id"]
        got = by_id[rid]
        ok = True
        reasons: list[str] = []

        if got.decision != gt["then"]["decision"]:
            ok = False; reasons.append(f"dec {got.decision}!={gt['then']['decision']}")
        if got.reason != gt["then"]["reason"]:
            ok = False; reasons.append(f"reason {got.reason}!={gt['then']['reason']}")
        if got.freeze != gt["then"]["freeze"]:
            ok = False; reasons.append(f"freeze {got.freeze}!={gt['then']['freeze']}")
        if got.stop != gt["stop"]:
            ok = False; reasons.append(f"stop {got.stop}!={gt['stop']}")

        if rid == "F-25":
            refs: list[str] = []
            collect_referenced_facts(got.when, refs)
            if not any(f.startswith("unknown.") for f in refs):
                ok = False; reasons.append(f"expected unknown.*, got {got.when}")
        else:
            if not asts_semantically_equal(got.when, gt["when"]):
                ok = False; reasons.append(f"AST mismatch:\n    GOT: {got.when}\n    EXP: {gt['when']}")
            if _echo_fact_set(got.when) != _echo_fact_set(gt["when"]):
                ok = False; reasons.append(f"fact-set mismatch: {_echo_fact_set(got.when)} != {_echo_fact_set(gt['when'])}")

        if ok:
            passed += 1
            print(f"  [PASS] {rid}")
        else:
            print(f"  [FAIL] {rid}: {'; '.join(reasons)}")
            print(f"    TEXT: {txt}")
            failures.append(rid)

    print("=" * 60)
    print(f"ROUND-TRIP FUZZ RESULT: {passed}/{len(GROUND_TRUTH_RULES)} PASSED ({100*passed/len(GROUND_TRUTH_RULES):.1f}%) in {compile_secs:.2f}s")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())

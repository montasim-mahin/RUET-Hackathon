from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx
import pytest

from app.compiler import StubRuleCompiler
from app.evaluator import CompiledRule, CompiledRuleset
from app.main import create_app
from app.sequencer import SessionManager


def _cust(cid: str = "C-1") -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 100,
        "last_active_days": 1,
        "avg_monthly_out": 10000,
        "home_geo": "Dhaka",
    }


def _start(sid: str, rules: list[dict[str, Any]], default: dict[str, Any] | None = None, hold_cap: int = 5) -> dict[str, Any]:
    return {
        "session_id": sid,
        "seq": 1,
        "type": "SESSION_START",
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": hold_cap,
            "gap_timeout_ms": 200,
            "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}],
            "rules": {
                "version": "R-1",
                "default": default or {"decision": "APPROVE", "reason": "NONE"},
                "rules": rules,
            },
        },
    }


@pytest.mark.asyncio
async def test_priority_tie_break_disabled_rules_and_multi_rule_resolution() -> None:
    rules = [
        # Priority tie = 10 -> "R-10" comes BEFORE "R-2" in Unicode code-point order!
        {
            "id": "R-2",
            "priority": 10,
            "enabled": True,
            "text": "stub",
            "_compiled": {
                "when": {"fact": "txn.hour", "op": "gte", "value": 0},
                "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": False},
                "stop": True,
            },
        },
        {
            "id": "R-10",
            "priority": 10,
            "enabled": True,
            "text": "stub",
            "_compiled": {
                "when": {"fact": "account.balance", "op": "gte", "value": 1000},
                "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
                "stop": False,
            },
        },
        # Disabled rule -> its fact f.bills_20m MUST NOT appear in facts!
        {
            "id": "R-DISABLED",
            "priority": 1,
            "enabled": False,
            "text": "stub",
            "_compiled": {
                "when": {"fact": "f.bills_20m", "op": "gte", "value": 0},
                "then": {"decision": "DECLINE", "reason": "CARD_TESTING", "freeze": True},
                "stop": True,
            },
        },
    ]
    app = create_app(StubRuleCompiler())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.post("/decide", json=_start("S-EDGE", rules))).status_code == 200
        r = await client.post(
            "/decide",
            json={
                "session_id": "S-EDGE",
                "seq": 2,
                "type": "BILL_PAY",
                "ts": "2026-12-10T22:05:00+06:00",
                "received_at": "2026-12-10T22:05:00+06:00",
                "customer": _cust(),
                "account_id": "A-1",
                "amount": 1000,
                "biller_category": "ELECTRICITY",
                "extra_unknown_field_ignored": {"hello": "world"},
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["matched_rules"] == ["R-10", "R-2"]
        assert body["decision"] == "DECLINE"
        assert body["reason_codes"] == ["ACCOUNT_TAKEOVER", "MULE_ACTIVITY"]
        assert "f.bills_20m" not in body["facts"]
        assert body["facts"]["account.balance"] == 50000
        assert body["facts"]["txn.hour"] == 22


@pytest.mark.asyncio
async def test_default_hold_consumes_capacity() -> None:
    app = create_app(StubRuleCompiler())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (
            await client.post(
                "/decide",
                json=_start("S-DEF", [], default={"decision": "HOLD", "reason": "MULE_ACTIVITY"}, hold_cap=1),
            )
        ).status_code == 200

        def bill(seq: int) -> dict[str, Any]:
            return {
                "session_id": "S-DEF",
                "seq": seq,
                "type": "BILL_PAY",
                "ts": f"2026-12-10T22:0{seq}:00+06:00",
                "received_at": f"2026-12-10T22:0{seq}:00+06:00",
                "customer": _cust(),
                "account_id": "A-1",
                "amount": 1000,
                "biller_category": "WATER",
            }

        r2 = await client.post("/decide", json=bill(2))
        assert r2.json()["decision"] == "HOLD" and r2.json()["reason_codes"] == ["MULE_ACTIVITY"]

        # 2nd HOLD in same hour exceeds cap=1 -> APPROVE with HOLD_CAPACITY_EXCEEDED
        r3 = await client.post("/decide", json=bill(3))
        assert r3.json()["decision"] == "APPROVE" and r3.json()["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]


@pytest.mark.asyncio
async def test_background_compile_fallback_never_timeouts_or_422s() -> None:
    class SlowCompiler:
        async def compile_ruleset(self, raw_ruleset: dict[str, Any]) -> CompiledRuleset:
            await asyncio.sleep(0.35)
            return CompiledRuleset(
                version="R-SLOW",
                default_decision="APPROVE",
                default_reason="NONE",
                rules=[
                    CompiledRule(
                        id="R-SLOW-1",
                        priority=10,
                        enabled=True,
                        when={"fact": "event.amount", "op": "gte", "value": 500},
                        decision="DECLINE",
                        reason="ACCOUNT_TAKEOVER",
                        freeze=False,
                        stop=True,
                    )
                ],
            )

    app = create_app(SlowCompiler())
    # Force budget to 0.1s so SESSION_START triggers background compile fallback
    app.state.manager.compile_wait_timeout_s = 0.1
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        t0 = time.monotonic()
        r1 = await client.post("/decide", json=_start("S-BG", []))
        assert r1.status_code == 200 and r1.json()["decision"] == "ACK"
        assert time.monotonic() - t0 < 0.25

        # Next event awaits background compile and sees R-SLOW-1!
        r2 = await client.post(
            "/decide",
            json={
                "session_id": "S-BG",
                "seq": 2,
                "type": "BILL_PAY",
                "ts": "2026-12-10T22:01:00+06:00",
                "received_at": "2026-12-10T22:01:00+06:00",
                "customer": _cust(),
                "account_id": "A-1",
                "amount": 1000,
                "biller_category": "GAS",
            },
        )
        assert r2.status_code == 200
        assert r2.json()["decision"] == "DECLINE"
        assert r2.json()["matched_rules"] == ["R-SLOW-1"]


@pytest.mark.asyncio
async def test_extended_validation_matrix() -> None:
    app = create_app(StubRuleCompiler())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.post("/decide", json=_start("S-VM", []))).status_code == 200

        # 1. received_at < ts -> INVALID_FIELD
        r = await client.post(
            "/decide",
            json={
                "session_id": "S-VM",
                "seq": 2,
                "type": "SESSION_END",
                "ts": "2026-12-10T22:10:00+06:00",
                "received_at": "2026-12-10T22:09:59+06:00",
            },
        )
        assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

        # 2. Float amount -> INVALID_FIELD
        r = await client.post(
            "/decide",
            json={
                "session_id": "S-VM",
                "seq": 2,
                "type": "BILL_PAY",
                "ts": "2026-12-10T22:10:00+06:00",
                "received_at": "2026-12-10T22:10:00+06:00",
                "customer": _cust(),
                "account_id": "A-1",
                "amount": 100.5,
                "biller_category": "GAS",
            },
        )
        assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

        # 3. Invalid calendar date in counterparty.first_seen -> INVALID_FIELD
        r = await client.post(
            "/decide",
            json={
                "session_id": "S-VM",
                "seq": 2,
                "type": "TRANSFER",
                "ts": "2026-12-10T22:10:00+06:00",
                "received_at": "2026-12-10T22:10:00+06:00",
                "customer": _cust(),
                "account_id": "A-1",
                "amount": 500,
                "rail": "NPSB",
                "device_id": "D-1",
                "geo": "Dhaka",
                "counterparty": {"account_id": "X-1", "bank": "EBL", "name": "A", "first_seen": "2026-02-30"},
            },
        )
        assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

        # 4. INTERNAL transfer to unknown receiver account -> UNKNOWN_ACCOUNT
        r = await client.post(
            "/decide",
            json={
                "session_id": "S-VM",
                "seq": 2,
                "type": "TRANSFER",
                "ts": "2026-12-10T22:10:00+06:00",
                "received_at": "2026-12-10T22:10:00+06:00",
                "customer": _cust(),
                "account_id": "A-1",
                "amount": 500,
                "rail": "INTERNAL",
                "device_id": "D-1",
                "geo": "Dhaka",
                "counterparty": {"account_id": "A-NOPE", "bank": "Byte City Bank", "name": "B", "first_seen": None},
            },
        )
        assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_ACCOUNT"}

        # 5. LOGIN success=1 (int instead of bool) -> INVALID_FIELD
        r = await client.post(
            "/decide",
            json={
                "session_id": "S-VM",
                "seq": 2,
                "type": "LOGIN",
                "ts": "2026-12-10T22:10:00+06:00",
                "received_at": "2026-12-10T22:10:00+06:00",
                "customer": _cust(),
                "device_id": "D-1",
                "geo": "Dhaka",
                "success": 1,
            },
        )
        assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

        # 6. ANALYST_VERDICT ref_seq=0 -> INVALID_FIELD
        r = await client.post(
            "/decide",
            json={
                "session_id": "S-VM",
                "seq": 2,
                "type": "ANALYST_VERDICT",
                "ts": "2026-12-10T22:10:00+06:00",
                "received_at": "2026-12-10T22:10:00+06:00",
                "ref_seq": 0,
                "verdict": "FRAUD",
            },
        )
        assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}


@pytest.mark.asyncio
async def test_duplicate_session_start_does_not_wipe_state() -> None:
    app = create_app(StubRuleCompiler())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        start_ev = _start("S-DUPSTART", [])
        r1 = await client.post("/decide", json=start_ev)
        assert r1.status_code == 200

        # Spend 5000 -> balance becomes 45000
        r2 = await client.post(
            "/decide",
            json={
                "session_id": "S-DUPSTART",
                "seq": 2,
                "type": "BILL_PAY",
                "ts": "2026-12-10T22:01:00+06:00",
                "received_at": "2026-12-10T22:01:00+06:00",
                "customer": _cust(),
                "account_id": "A-1",
                "amount": 5000,
                "biller_category": "GAS",
            },
        )
        assert r2.json()["balance_after"] == 45000

        # Duplicate SESSION_START with different received_at -> returns cached ACK, does NOT reset balance!
        dup_start = dict(start_ev, received_at="2026-12-10T22:05:00+06:00")
        r_dup = await client.post("/decide", json=dup_start)
        assert r_dup.status_code == 200 and r_dup.json() == r1.json()

        # Mutated SESSION_START -> 409 PAYLOAD_MISMATCH
        bad_start = dict(start_ev, config=dict(start_ev["config"], hold_capacity_per_hour=99))
        r_bad = await client.post("/decide", json=bad_start)
        assert r_bad.status_code == 409 and r_bad.json() == {"error": "PAYLOAD_MISMATCH"}

        # Spend another 5000 -> balance MUST be 40000 (not 45000!)
        r3 = await client.post(
            "/decide",
            json={
                "session_id": "S-DUPSTART",
                "seq": 3,
                "type": "BILL_PAY",
                "ts": "2026-12-10T22:02:00+06:00",
                "received_at": "2026-12-10T22:02:00+06:00",
                "customer": _cust(),
                "account_id": "A-1",
                "amount": 5000,
                "biller_category": "GAS",
            },
        )
        assert r3.json()["balance_after"] == 40000


@pytest.mark.asyncio
async def test_empty_string_memo_is_present_vs_null() -> None:
    rules = [
        {
            "id": "R-EMPTY-MEMO",
            "priority": 10,
            "enabled": True,
            "text": "stub",
            "_compiled": {
                "when": {"fact": "f.last_memo", "op": "eq", "value": ""},
                "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
                "stop": True,
            },
        }
    ]
    app = create_app(StubRuleCompiler())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.post("/decide", json=_start("S-EM", rules))).status_code == 200
        # seq 2: TRANSFER with memo="" (empty string is PRESENT!)
        await client.post(
            "/decide",
            json={
                "session_id": "S-EM",
                "seq": 2,
                "type": "TRANSFER",
                "ts": "2026-12-10T22:01:00+06:00",
                "received_at": "2026-12-10T22:01:00+06:00",
                "customer": _cust(),
                "account_id": "A-1",
                "amount": 1000,
                "rail": "NPSB",
                "device_id": "D-1",
                "geo": "Dhaka",
                "counterparty": {"account_id": "X-1", "bank": "EBL", "name": "A", "first_seen": None},
                "memo": "",
            },
        )
        # seq 3: f.last_memo MUST be "" (NOT None!) -> matches R-EMPTY-MEMO!
        r3 = await client.post(
            "/decide",
            json={
                "session_id": "S-EM",
                "seq": 3,
                "type": "TRANSFER",
                "ts": "2026-12-10T22:02:00+06:00",
                "received_at": "2026-12-10T22:02:00+06:00",
                "customer": _cust(),
                "account_id": "A-1",
                "amount": 1000,
                "rail": "NPSB",
                "device_id": "D-1",
                "geo": "Dhaka",
                "counterparty": {"account_id": "X-1", "bank": "EBL", "name": "A", "first_seen": None},
                "memo": None,
            },
        )
        assert r3.json()["facts"]["f.last_memo"] == ""
        assert r3.json()["decision"] == "HOLD"

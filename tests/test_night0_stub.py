from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.compiler import StubRuleCompiler
from app.main import create_app


def _load_night0() -> dict[str, Any]:
    path = Path(__file__).resolve().parent.parent / "Night_Watch_Night_0.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.asyncio
async def test_health() -> None:
    app = create_app(StubRuleCompiler())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.get("/health")
        assert r.status_code == 200
        assert r.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_night0_exact_field_by_field_with_ooo_wave() -> None:
    data = _load_night0()
    deliveries = data["deliveries"]
    app = create_app(StubRuleCompiler())
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Index deliveries by seq for wave replay
        by_seq = {d["event"]["seq"]: d for d in deliveries}

        # seq 1 & 2 sequential
        for seq in (1, 2):
            d = by_seq[seq]
            r = await client.post("/decide", json=d["event"])
            assert r.status_code == d["status"]
            assert r.json() == d["body"]

        # Wave 0: OOO order [4, 3] with 50ms stagger
        async def send_delayed(ev: dict[str, Any], delay: float) -> httpx.Response:
            if delay > 0:
                await asyncio.sleep(delay)
            return await client.post("/decide", json=ev)

        r4, r3 = await asyncio.gather(
            send_delayed(by_seq[4]["event"], 0.0),
            send_delayed(by_seq[3]["event"], 0.05),
        )
        assert r3.status_code == by_seq[3]["status"]
        assert r3.json() == by_seq[3]["body"]
        assert r4.status_code == by_seq[4]["status"]
        assert r4.json() == by_seq[4]["body"]

        # seq 5, 6, 7 sequential
        for seq in (5, 6, 7):
            d = by_seq[seq]
            r = await client.post("/decide", json=d["event"])
            assert r.status_code == d["status"]
            got = r.json()
            exp = d["body"]
            for field in ("decision", "reason_codes", "matched_rules", "actions", "balance_after", "facts"):
                if field in exp:
                    assert got.get(field) == exp[field], f"Mismatch on seq={seq} field={field}: {got} vs {exp}"
            if "explanation" in exp:
                assert isinstance(got.get("explanation"), str) and len(got["explanation"]) > 0


@pytest.mark.asyncio
async def test_validation_errors_do_not_consume_seq() -> None:
    app = create_app(StubRuleCompiler())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # MALFORMED_JSON
        r = await client.post("/decide", content=b"{bad json", headers={"content-type": "application/json"})
        assert r.status_code == 400 and r.json() == {"error": "MALFORMED_JSON"}

        r = await client.post("/decide", content=b"[1,2,3]", headers={"content-type": "application/json"})
        assert r.status_code == 400 and r.json() == {"error": "MALFORMED_JSON"}

        # UNKNOWN_TYPE
        r = await client.post(
            "/decide",
            json={
                "session_id": "S-V1",
                "seq": 1,
                "type": "MAGIC_EVENT",
                "ts": "2026-12-10T22:00:00+06:00",
                "received_at": "2026-12-10T22:00:01+06:00",
            },
        )
        assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_TYPE"}

        # UNKNOWN_SESSION
        r = await client.post(
            "/decide",
            json={
                "session_id": "S-NOPE",
                "seq": 2,
                "type": "SESSION_END",
                "ts": "2026-12-10T22:00:00+06:00",
                "received_at": "2026-12-10T22:00:01+06:00",
            },
        )
        assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_SESSION"}

        # Start valid session S-V1
        start_ev = {
            "session_id": "S-V1",
            "seq": 1,
            "type": "SESSION_START",
            "ts": "2026-12-10T22:00:00+06:00",
            "received_at": "2026-12-10T22:00:00+06:00",
            "config": {
                "night_start": "2026-12-10T22:00:00+06:00",
                "night_end": "2026-12-11T04:00:00+06:00",
                "hold_capacity_per_hour": 5,
                "gap_timeout_ms": 200,
                "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
                "rules": {"version": "R-0", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
            },
        }
        r = await client.post("/decide", json=start_ev)
        assert r.status_code == 200

        # Invalid amount (bool True as int!) on seq=2 -> must NOT consume seq=2
        bad_bill = {
            "session_id": "S-V1",
            "seq": 2,
            "type": "BILL_PAY",
            "ts": "2026-12-10T22:01:00+06:00",
            "received_at": "2026-12-10T22:01:01+06:00",
            "customer": {
                "id": "C-1",
                "segment": "SALARIED",
                "age_band": "26-35",
                "account_age_days": 100,
                "last_active_days": 1,
                "avg_monthly_out": 5000,
                "home_geo": "Dhaka",
            },
            "account_id": "A-1",
            "amount": True,
            "biller_category": "ELECTRICITY",
        }
        r = await client.post("/decide", json=bad_bill)
        assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

        # Wrong timezone offset on seq=2
        bad_tz = dict(bad_bill, amount=500, ts="2026-12-10T22:01:00+00:00")
        r = await client.post("/decide", json=bad_tz)
        assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

        # UNKNOWN_ACCOUNT on seq=2
        bad_acc = dict(bad_bill, amount=500, account_id="A-999")
        r = await client.post("/decide", json=bad_acc)
        assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_ACCOUNT"}

        # Valid seq=2 STILL succeeds because 400s did not consume seq=2!
        good_bill = dict(bad_bill, amount=500)
        r = await client.post("/decide", json=good_bill)
        assert r.status_code == 200
        assert r.json()["decision"] == "APPROVE"
        assert r.json()["balance_after"] == 9500


@pytest.mark.asyncio
async def test_ooo_multi_drop_single_deadline_and_stale_seq() -> None:
    app = create_app(StubRuleCompiler())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Use 250ms gap timeout for fast test
        start_ev = {
            "session_id": "S-DROP",
            "seq": 1,
            "type": "SESSION_START",
            "ts": "2026-12-10T22:00:00+06:00",
            "received_at": "2026-12-10T22:00:00+06:00",
            "config": {
                "night_start": "2026-12-10T22:00:00+06:00",
                "night_end": "2026-12-11T04:00:00+06:00",
                "hold_capacity_per_hour": 5,
                "gap_timeout_ms": 250,
                "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
                "rules": {"version": "R-0", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
            },
        }
        assert (await client.post("/decide", json=start_ev)).status_code == 200

        # Drop seq 2,3,4,5,6 (5 consecutive drops) and send seq=7!
        # Must wait ~250ms (NOT 5*250ms = 1250ms)
        t0 = time.monotonic()
        r7 = await client.post(
            "/decide",
            json={
                "session_id": "S-DROP",
                "seq": 7,
                "type": "SESSION_END",
                "ts": "2026-12-10T22:10:00+06:00",
                "received_at": "2026-12-10T22:10:01+06:00",
            },
        )
        elapsed = time.monotonic() - t0
        assert r7.status_code == 200
        assert elapsed < 0.7, f"Chained gap timer detected! Took {elapsed:.2f}s"

        # Late copy of dropped seq=3 -> 409 STALE_SEQ
        r3 = await client.post(
            "/decide",
            json={
                "session_id": "S-DROP",
                "seq": 3,
                "type": "SESSION_END",
                "ts": "2026-12-10T22:03:00+06:00",
                "received_at": "2026-12-10T22:15:00+06:00",
            },
        )
        assert r3.status_code == 409 and r3.json() == {"error": "STALE_SEQ"}


@pytest.mark.asyncio
async def test_idempotency_ignores_received_at_and_detects_mismatch() -> None:
    app = create_app(StubRuleCompiler())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        start_ev = {
            "session_id": "S-IDEM",
            "seq": 1,
            "type": "SESSION_START",
            "ts": "2026-12-10T22:00:00+06:00",
            "received_at": "2026-12-10T22:00:00+06:00",
            "config": {
                "night_start": "2026-12-10T22:00:00+06:00",
                "night_end": "2026-12-11T04:00:00+06:00",
                "hold_capacity_per_hour": 5,
                "gap_timeout_ms": 200,
                "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
                "rules": {"version": "R-0", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
            },
        }
        assert (await client.post("/decide", json=start_ev)).status_code == 200

        bill = {
            "session_id": "S-IDEM",
            "seq": 2,
            "type": "BILL_PAY",
            "ts": "2026-12-10T22:01:00+06:00",
            "received_at": "2026-12-10T22:01:01+06:00",
            "customer": {
                "id": "C-1",
                "segment": "SALARIED",
                "age_band": "26-35",
                "account_age_days": 100,
                "last_active_days": 1,
                "avg_monthly_out": 5000,
                "home_geo": "Dhaka",
            },
            "account_id": "A-1",
            "amount": 2000,
            "biller_category": "ELECTRICITY",
        }
        r1 = await client.post("/decide", json=bill)
        assert r1.status_code == 200 and r1.json()["balance_after"] == 8000

        # Duplicate with DIFFERENT received_at -> exact same stored response
        dup = dict(bill, received_at="2026-12-10T22:05:00+06:00")
        r2 = await client.post("/decide", json=dup)
        assert r2.status_code == 200 and r2.json() == r1.json()

        # Different amount on same seq -> 409 PAYLOAD_MISMATCH
        mutated = dict(bill, amount=3000)
        r3 = await client.post("/decide", json=mutated)
        assert r3.status_code == 409 and r3.json() == {"error": "PAYLOAD_MISMATCH"}


@pytest.mark.asyncio
async def test_concurrency_30_rush_withdrawals() -> None:
    app = create_app(StubRuleCompiler())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Opening balance 10000; 30 simultaneous withdrawals of 1000 -> exactly 10 APPROVE, 20 INSUFFICIENT_FUNDS
        start_ev = {
            "session_id": "S-RUSH",
            "seq": 1,
            "type": "SESSION_START",
            "ts": "2026-12-10T22:00:00+06:00",
            "received_at": "2026-12-10T22:00:00+06:00",
            "config": {
                "night_start": "2026-12-10T22:00:00+06:00",
                "night_end": "2026-12-11T04:00:00+06:00",
                "hold_capacity_per_hour": 5,
                "gap_timeout_ms": 1500,
                "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
                "rules": {"version": "R-0", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
            },
        }
        assert (await client.post("/decide", json=start_ev)).status_code == 200

        async def send_bill(seq: int) -> httpx.Response:
            return await client.post(
                "/decide",
                json={
                    "session_id": "S-RUSH",
                    "seq": seq,
                    "type": "BILL_PAY",
                    "ts": f"2026-12-10T22:01:{seq:02d}+06:00",
                    "received_at": f"2026-12-10T22:01:{seq:02d}+06:00",
                    "customer": {
                        "id": "C-1",
                        "segment": "SALARIED",
                        "age_band": "26-35",
                        "account_age_days": 100,
                        "last_active_days": 1,
                        "avg_monthly_out": 5000,
                        "home_geo": "Dhaka",
                    },
                    "account_id": "A-1",
                    "amount": 1000,
                    "biller_category": "ELECTRICITY",
                },
            )

        # Send all 30 concurrently in scrambled order!
        seqs = list(range(2, 32))
        scrambled = seqs[::-1]
        responses = await asyncio.gather(*(send_bill(s) for s in scrambled))
        by_seq = {s: r.json() for s, r in zip(scrambled, responses)}

        approves = [s for s in seqs if by_seq[s]["decision"] == "APPROVE"]
        declines = [s for s in seqs if by_seq[s]["decision"] == "DECLINE"]
        assert approves == list(range(2, 12))
        assert declines == list(range(12, 32))
        assert by_seq[11]["balance_after"] == 0
        assert all(by_seq[s]["reason_codes"] == ["INSUFFICIENT_FUNDS"] for s in declines)

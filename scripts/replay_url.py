"""Live HTTP replay & concurrency verifier for local or deployed Night Watch URL.

Usage:
    python scripts/replay_url.py http://127.0.0.1:8000
    python scripts/replay_url.py https://your-deployed-service.hf.space
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx


async def main(base_url: str) -> None:
    base = base_url.rstrip("/")
    night0_path = Path(__file__).resolve().parent.parent / "Night_Watch_Night_0.json"
    data = json.loads(night0_path.read_text(encoding="utf-8"))
    by_seq = {d["event"]["seq"]: d for d in data["deliveries"]}

    # Use a fresh session_id so re-running against the same live server always tests fresh state
    fresh_sid = f"LIVE-N0-{int(time.time())}"
    for d in by_seq.values():
        d["event"] = dict(d["event"], session_id=fresh_sid)

    async with httpx.AsyncClient(base_url=base, timeout=15.0) as client:
        # 1. Health check
        t0 = time.monotonic()
        rh = await client.get("/health")
        assert rh.status_code == 200 and rh.json() == {"status": "ok"}, f"Health failed: {rh.status_code} {rh.text}"
        print(f"[PASS] GET /health -> 200 {rh.json()} ({time.monotonic()-t0:.2f}s)")

        # 2. Night 0 full replay including OOO wave [4, 3]
        for seq in (1, 2):
            t = time.monotonic()
            r = await client.post("/decide", json=by_seq[seq]["event"])
            assert r.status_code == by_seq[seq]["status"] and r.json() == by_seq[seq]["body"], (
                f"seq={seq} mismatch: {r.status_code} {r.text}"
            )
            print(f"[PASS] seq={seq} ({by_seq[seq]['event']['type']}) in {time.monotonic()-t:.2f}s")

        async def send_delayed(ev: dict[str, Any], delay: float) -> httpx.Response:
            if delay > 0:
                await asyncio.sleep(delay)
            return await client.post("/decide", json=ev)

        t = time.monotonic()
        r4, r3 = await asyncio.gather(
            send_delayed(by_seq[4]["event"], 0.0),
            send_delayed(by_seq[3]["event"], 0.05),
        )
        assert r3.status_code == 200 and r3.json() == by_seq[3]["body"]
        assert r4.status_code == 200 and r4.json() == by_seq[4]["body"]
        print(f"[PASS] OOO wave [4, 3] reordered cleanly in {time.monotonic()-t:.2f}s")

        for seq in (5, 6, 7):
            t = time.monotonic()
            r = await client.post("/decide", json=by_seq[seq]["event"])
            assert r.status_code == by_seq[seq]["status"], f"seq={seq} status {r.status_code}"
            got, exp = r.json(), by_seq[seq]["body"]
            for field in ("decision", "reason_codes", "matched_rules", "actions", "balance_after", "facts"):
                if field in exp:
                    assert got.get(field) == exp[field], f"seq={seq} field={field} mismatch: {got} vs {exp}"
            print(f"[PASS] seq={seq} ({by_seq[seq]['event']['type']}) in {time.monotonic()-t:.2f}s -> {got['decision']}")

        # 3. 30-request concurrency burst
        burst_sid = f"LIVE-BURST-{int(time.time())}"
        r_start = await client.post(
            "/decide",
            json={
                "session_id": burst_sid,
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
            },
        )
        assert r_start.status_code == 200

        async def send_bill(seq: int) -> httpx.Response:
            return await client.post(
                "/decide",
                json={
                    "session_id": burst_sid,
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

        t = time.monotonic()
        seqs = list(range(2, 32))
        resps = await asyncio.gather(*(send_bill(s) for s in reversed(seqs)))
        by_s = {s: r.json() for s, r in zip(reversed(seqs), resps)}
        approves = [s for s in seqs if by_s[s]["decision"] == "APPROVE"]
        assert approves == list(range(2, 12)) and by_s[11]["balance_after"] == 0
        print(f"[PASS] 30 concurrent scrambled withdrawals -> exact 10 APPROVE / 20 INSUFFICIENT_FUNDS ({time.monotonic()-t:.2f}s)")
        print("\nALL LIVE ENDPOINT CHECKS PASSED 100%!")


if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
    asyncio.run(main(url))

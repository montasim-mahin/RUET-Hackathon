from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from app.features import (
    BUILTIN_FACT_KEYWORDS,
    FEATURE_SPECS,
    HistoryEntry,
    compute_builtin_fact,
    compute_feature,
)

BASE_TS = datetime.fromisoformat("2026-12-10T23:30:00+06:00")


def _cust(cid: str = "C-1", home_geo: str = "Dhaka", avg: int = 30000) -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 500,
        "last_active_days": 1,
        "avg_monthly_out": avg,
        "home_geo": home_geo,
    }


def _entry(seq: int, mins_ago: int, event: dict[str, Any], extra_secs: int = 0) -> HistoryEntry:
    ts = BASE_TS - timedelta(minutes=mins_ago, seconds=extra_secs)
    return HistoryEntry(seq=seq, ts=ts, event=event)


def test_all_8_builtin_facts() -> None:
    assert len(BUILTIN_FACT_KEYWORDS) == 8

    # Midnight Dhaka calendar diff test: 2026-12-11T00:05:00+06:00 vs first_seen 2026-12-10 -> 1 day
    midnight_ts = datetime.fromisoformat("2026-12-11T00:05:00+06:00")
    ben_ts = datetime.fromisoformat("2026-12-10T23:54:30+06:00")  # 10m30s ago -> floor = 10
    history = [
        HistoryEntry(
            seq=2,
            ts=ben_ts,
            event={
                "type": "BENEFICIARY_ADD",
                "customer": _cust("C-1"),
                "beneficiary": {"account_id": "X-55", "bank": "EBL", "name": "Payee"},
            },
        )
    ]

    transfer_ev = {
        "type": "TRANSFER",
        "customer": _cust("C-1", home_geo="Dhaka", avg=0),  # avg=0 -> max(1, 0) = 1
        "account_id": "A-1",
        "amount": 500,
        "rail": "NPSB",
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {
            "account_id": "X-55",
            "bank": "EBL",
            "name": "Payee",
            "first_seen": "2026-12-10",
        },
    }

    assert compute_builtin_fact("account.balance", transfer_ev, midnight_ts, 42000, set(), history) == 42000
    assert compute_builtin_fact("txn.hour", transfer_ev, midnight_ts, 42000, set(), history) == 0
    assert compute_builtin_fact("txn.geo_is_home", transfer_ev, midnight_ts, 42000, set(), history) is True
    assert compute_builtin_fact("txn.amount_pct_of_monthly_avg", transfer_ev, midnight_ts, 42000, set(), history) == 50000
    assert compute_builtin_fact("counterparty.is_new", transfer_ev, midnight_ts, 42000, set(), history) is False
    assert compute_builtin_fact("counterparty.first_seen_days", transfer_ev, midnight_ts, 42000, set(), history) == 1
    assert compute_builtin_fact("counterparty.confirmed_fraud", transfer_ev, midnight_ts, 42000, set(), history) is False
    assert compute_builtin_fact("counterparty.confirmed_fraud", transfer_ev, midnight_ts, 42000, {"X-55"}, history) is True
    assert compute_builtin_fact("counterparty.mins_since_beneficiary_add", transfer_ev, midnight_ts, 42000, set(), history) == 10

    # CARD_TXN has no geo and is not TRANSFER -> geo_is_home and all counterparty.* must be None
    card_ev = {
        "type": "CARD_TXN",
        "customer": _cust("C-1", avg=20000),
        "account_id": "A-1",
        "amount": 1500,
        "card_id": "CARD-1",
        "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
        "entry_mode": "POS",
    }
    assert compute_builtin_fact("txn.geo_is_home", card_ev, BASE_TS, 10000, set(), []) is None
    assert compute_builtin_fact("counterparty.is_new", card_ev, BASE_TS, 10000, set(), []) is None
    assert compute_builtin_fact("counterparty.confirmed_fraud", card_ev, BASE_TS, 10000, {"X-55"}, []) is None
    assert compute_builtin_fact("txn.amount_pct_of_monthly_avg", card_ev, BASE_TS, 10000, set(), []) == 7  # floor(150000/20000)


def test_all_49_features_exact_semantics_and_boundaries() -> None:
    """Verify every single one of the 49 features from Rule Language §2."""
    assert len(FEATURE_SPECS) == 49
    tested: set[str] = set()

    def check(name: str, ev: dict[str, Any], hist: list[HistoryEntry], expected: Any) -> None:
        got = compute_feature(name, ev, BASE_TS, hist)
        assert got == expected and type(got) is type(expected), f"{name}: got {got!r}, expected {expected!r}"
        tested.add(name)

    # Rich history covering all event types and exact boundary tests ([t - W, t] inclusive vs t - W - 1s excluded)
    hist = [
        # 121m ago (outside 120m window)
        _entry(1, 120, {"type": "CARD_TXN", "customer": _cust(), "account_id": "A-1", "amount": 99999, "card_id": "K-1"}, extra_secs=1),
        # 90m exact boundary (inclusive!)
        _entry(2, 90, {"type": "MFS_CASHOUT", "customer": _cust(), "account_id": "A-1", "amount": 4000, "agent_id": "AG-1", "geo": "Dhaka", "memo": "mfs1"}),
        _entry(3, 90, {"type": "TRANSFER", "customer": _cust(), "account_id": "A-1", "amount": 3000, "device_id": "D-1", "counterparty": {"account_id": "X-1", "first_seen": None}, "memo": "tr1"}),
        # 60m exact boundary
        _entry(4, 60, {"type": "LOGIN", "customer": _cust(), "device_id": "D-1", "geo": "Dhaka", "success": False}),
        _entry(5, 60, {"type": "TRANSFER", "customer": _cust("C-2"), "account_id": "A-2", "amount": 12000, "device_id": "D-1", "counterparty": {"account_id": "X-1", "first_seen": "2026-01-01"}}),
        # 45m ago
        _entry(6, 45, {"type": "MFS_CASHOUT", "customer": _cust(), "account_id": "A-1", "amount": 7500, "agent_id": "AG-2", "geo": "Dhaka", "memo": None}),
        _entry(7, 45, {"type": "LOGIN", "customer": _cust(), "device_id": "D-2", "geo": "Dhaka", "success": False}),
        # 30m ago
        _entry(8, 30, {"type": "CARD_TXN", "customer": _cust(), "account_id": "A-1", "amount": 5000, "card_id": "K-1"}),
        _entry(9, 30, {"type": "TRANSFER", "customer": _cust(), "account_id": "A-1", "amount": 15000, "device_id": "D-1", "counterparty": {"account_id": "X-1", "first_seen": None}, "memo": "latest_tr"}),
        # 25m ago
        _entry(10, 25, {"type": "LOGIN", "customer": _cust(), "device_id": "D-1", "geo": "Dhaka", "success": False}),
        # 20m ago
        _entry(11, 20, {"type": "BILL_PAY", "customer": _cust(), "account_id": "A-1", "amount": 1000, "biller_category": "GAS"}),
        _entry(12, 20, {"type": "PASSWORD_RESET", "customer": _cust(), "device_id": "D-1", "method": "SMS_OTP"}),
        # 15m ago
        _entry(13, 15, {"type": "CARD_TXN", "customer": _cust(), "account_id": "A-1", "amount": 200, "card_id": "K-1"}),
        _entry(14, 15, {"type": "DEVICE_CHANGE", "customer": _cust(), "old_device_id": "D-1", "new_device_id": "D-NEW"}),
        _entry(15, 15, {"type": "SIM_SWAP", "customer": _cust()}),
        # 10m ago
        _entry(16, 10, {"type": "CARD_TXN", "customer": _cust(), "account_id": "A-1", "amount": 100, "card_id": "K-1"}),
        _entry(17, 10, {"type": "MFS_CASHOUT", "customer": _cust(), "account_id": "A-1", "amount": 2000, "agent_id": "AG-2", "geo": "Dhaka", "memo": "mfs_latest"}),
        # 5m ago
        _entry(18, 5, {"type": "CARD_TXN", "customer": _cust(), "account_id": "A-1", "amount": 50, "card_id": "K-1"}),
        _entry(19, 5, {"type": "LOGIN", "customer": _cust(), "device_id": "D-1", "geo": "Dhaka", "success": True}),
    ]

    # Current events of each type
    mfs_now = {"type": "MFS_CASHOUT", "customer": _cust(), "account_id": "A-1", "amount": 500, "agent_id": "AG-3", "geo": "Dhaka"}
    card_now = {"type": "CARD_TXN", "customer": _cust(), "account_id": "A-1", "amount": 8000, "card_id": "K-1"}
    tr_now = {"type": "TRANSFER", "customer": _cust(), "account_id": "A-1", "amount": 1000, "device_id": "D-1", "counterparty": {"account_id": "X-1", "first_seen": None}}

    # 1. f.agents_90m (incl current: AG-1, AG-2, AG-3 = 3; on tr_now current doesn't qualify -> 2)
    check("f.agents_90m", mfs_now, hist, 3)
    assert compute_feature("f.agents_90m", tr_now, BASE_TS, hist) == 2

    # 2. f.bills_20m
    check("f.bills_20m", tr_now, hist, 1)

    # 3-8. Card features
    check("f.card_30m", card_now, hist, 4)        # seqs 8, 13, 16, 18
    check("f.card_cnt_5m", card_now, hist, 1)     # seq 18
    check("f.card_count_10m", card_now, hist, 2)  # seqs 16, 18
    check("f.card_max_120m", card_now, hist, 8000)  # incl current 8000 > 5000 (seq 1 excluded at 120m+1s!)
    check("f.card_max_30m", card_now, hist, 5000)   # excl current -> max(5000, 200, 100, 50)
    check("f.card_txn_15m", card_now, hist, 3)    # seqs 13, 16, 18
    check("f.small_card_10m", card_now, hist, 2)  # seqs 16 (100<=100), 18 (50<=100)

    # 9-11. MFS cashout features
    check("f.cash_count_60m", mfs_now, hist, 2)   # seqs 6, 17 (seq 2 is 90m ago)
    check("f.cash_max_45m", mfs_now, hist, 7500)  # seqs 6 (7500), 17 (2000)
    check("f.cashouts_10m", mfs_now, hist, 1)     # seq 17

    # 12-17. Counterparty & Device & Customer features
    check("f.cp_senders_30m", tr_now, hist, 1)      # seq 9 (A-1) + tr_now (A-1) -> 1 distinct
    check("f.cust_amt_60m", tr_now, hist, 15000)    # seq 9 TRANSFER (LOGINs skipped)
    check("f.dev_big_60m", tr_now, hist, 2)         # seq 5 (12000), seq 9 (15000)
    check("f.dev_fail_30m", tr_now, hist, 1)        # seq 10 (D-1 fail at 25m)
    check("f.dev_people_60m", tr_now, hist, 2)      # C-1 & C-2 on D-1
    check("f.devices_60m", tr_now, hist, 2)         # D-1 & D-2 for C-1

    # 18-22. Failed login features
    check("f.failed_25m", tr_now, hist, 1)          # seq 10
    check("f.failed_logins_20m", tr_now, hist, 0)
    check("f.failed_logins_30m", tr_now, hist, 1)   # seq 10
    check("f.failed_logins_45m", tr_now, hist, 2)   # seqs 7, 10
    check("f.failed_logins_60m", tr_now, hist, 3)   # seqs 4, 7, 10

    # 23-25. Latest field features
    check("f.last_memo", tr_now, hist, "latest_tr")
    check("f.last_out_memo", tr_now, hist, "mfs_latest")
    check("f.last_reset_method", tr_now, hist, "SMS_OTP")

    # 26-32. mins_since & new_device
    check("f.mins_since_device_change", tr_now, hist, 15)
    check("f.mins_since_fail", tr_now, hist, 25)
    check("f.mins_since_login", tr_now, hist, 5)
    check("f.mins_since_out", tr_now, hist, 5)      # seq 18 CARD_TXN at 5m
    check("f.mins_since_reset", tr_now, hist, 20)
    check("f.mins_since_sim_swap", tr_now, hist, 15)
    check("f.new_device", tr_now, hist, "D-NEW")

    # 33-44. Outgoing counts & sums for A-1
    # A-1 outgoing events in hist:
    # 90m: seq 2 (4000), seq 3 (3000)
    # 45m: seq 6 (7500)
    # 30m: seq 8 (5000), seq 9 (15000)
    # 20m: seq 11 (1000)
    # 15m: seq 13 (200)
    # 10m: seq 16 (100), seq 17 (2000)
    # 5m:  seq 18 (50)
    check("f.out_count_10m", tr_now, hist, 3)   # 16, 17, 18
    check("f.out_count_15m", tr_now, hist, 4)   # 13, 16, 17, 18
    check("f.out_count_20m", tr_now, hist, 5)   # 11..18
    check("f.out_count_25m", tr_now, hist, 5)
    check("f.out_count_30m", tr_now, hist, 7)   # 8, 9, 11..18
    check("f.out_cnt_60m", tr_now, hist, 8)     # 6, 8, 9, 11..18
    check("f.out_new_sum_90m", tr_now, hist, 18000)  # seq 3 (3000) + seq 9 (15000)
    check("f.out_sum_15m", tr_now, hist, 2350)       # 200+100+2000+50
    check("f.out_sum_30m", tr_now, hist, 23350)      # 5000+15000+1000+2350
    check("f.out_sum_30m_inc", tr_now, hist, 24350)  # +1000 current!
    check("f.out_sum_60m", tr_now, hist, 30850)      # +7500
    check("f.out_sum_90m", tr_now, hist, 37850)      # +4000+3000

    # 45-49. Payee sender distincts & tr_max
    check("f.payers_60m", tr_now, hist, 2)         # A-2 (seq 5), A-1 (seq 9)
    check("f.senders_15m", tr_now, hist, 1)        # only tr_now (A-1) in 15m
    check("f.senders_to_cp_60m", tr_now, hist, 2)  # A-2, A-1
    check("f.tr_max_60m", tr_now, hist, 15000)     # seq 9

    assert tested == set(FEATURE_SPECS.keys()), f"Untested features: {set(FEATURE_SPECS.keys()) - tested}"

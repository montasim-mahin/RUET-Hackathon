from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Callable

from app.validator import MONEY_OUT_TYPES, is_strict_int

OUTGOING_TYPES: frozenset[str] = MONEY_OUT_TYPES

# All 36 event.* keywords from Rule Language §2
EVENT_FIELD_KEYWORDS: frozenset[str] = frozenset({
    "event.type",
    "event.amount",
    "event.account_id",
    "event.customer.id",
    "event.customer.segment",
    "event.customer.age_band",
    "event.customer.account_age_days",
    "event.customer.last_active_days",
    "event.customer.avg_monthly_out",
    "event.customer.home_geo",
    "event.geo",
    "event.device_id",
    "event.rail",
    "event.memo",
    "event.counterparty.account_id",
    "event.counterparty.bank",
    "event.counterparty.name",
    "event.counterparty.first_seen",
    "event.agent_id",
    "event.card_id",
    "event.merchant.id",
    "event.merchant.category",
    "event.merchant.country",
    "event.entry_mode",
    "event.biller_category",
    "event.source",
    "event.source_country",
    "event.success",
    "event.old_device_id",
    "event.new_device_id",
    "event.method",
    "event.beneficiary.account_id",
    "event.beneficiary.bank",
    "event.beneficiary.name",
    "event.ref_seq",
    "event.verdict",
})

BUILTIN_FACT_KEYWORDS: frozenset[str] = frozenset({
    "account.balance",
    "txn.hour",
    "txn.geo_is_home",
    "txn.amount_pct_of_monthly_avg",
    "counterparty.is_new",
    "counterparty.first_seen_days",
    "counterparty.confirmed_fraud",
    "counterparty.mins_since_beneficiary_add",
})


@dataclass(frozen=True)
class HistoryEntry:
    seq: int
    ts: datetime
    event: dict[str, Any]


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    agg: str  # "count" | "sum" | "max" | "distinct" | "latest" | "mins_since"
    types: frozenset[str]
    key_path: str
    window_mins: int | None = None
    include_current: bool = False
    value_path: str | None = None
    predicate: Callable[[dict[str, Any]], bool] | None = None
    empty_value: Any = 0


def get_dotted(event: dict[str, Any], path: str) -> Any:
    """Resolve a dotted path on an event dict. Returns None if absent or null."""
    cur: Any = event
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
        if cur is None:
            return None
    return cur


def _strict_type_tag(v: Any) -> tuple[type, Any]:
    # In Python bool is a subclass of int, type(True) is bool != int, so (type(v), v) separates bool/int/str
    return (type(v), v)


def _pred_login_fail(ev: dict[str, Any]) -> bool:
    return ev.get("success") is False


def _pred_login_ok(ev: dict[str, Any]) -> bool:
    return ev.get("success") is True


def _pred_amt_gte_10000(ev: dict[str, Any]) -> bool:
    amt = ev.get("amount")
    return is_strict_int(amt) and amt >= 10000


def _pred_amt_lte_100(ev: dict[str, Any]) -> bool:
    amt = ev.get("amount")
    return is_strict_int(amt) and amt <= 100


def _pred_cp_first_seen_missing(ev: dict[str, Any]) -> bool:
    cp = ev.get("counterparty")
    if not isinstance(cp, dict):
        return True
    return cp.get("first_seen") is None


def _build_feature_specs() -> dict[str, FeatureSpec]:
    specs: list[FeatureSpec] = [
        # 1. f.agents_90m (INCLUDE CURRENT)
        FeatureSpec(
            name="f.agents_90m",
            agg="distinct",
            types=frozenset({"MFS_CASHOUT"}),
            key_path="account_id",
            window_mins=90,
            include_current=True,
            value_path="agent_id",
            empty_value=0,
        ),
        # 2. f.bills_20m
        FeatureSpec(
            name="f.bills_20m",
            agg="count",
            types=frozenset({"BILL_PAY"}),
            key_path="account_id",
            window_mins=20,
            include_current=False,
            empty_value=0,
        ),
        # 3-8. card features
        FeatureSpec(
            name="f.card_30m",
            agg="count",
            types=frozenset({"CARD_TXN"}),
            key_path="card_id",
            window_mins=30,
            include_current=False,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.card_cnt_5m",
            agg="count",
            types=frozenset({"CARD_TXN"}),
            key_path="card_id",
            window_mins=5,
            include_current=False,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.card_count_10m",
            agg="count",
            types=frozenset({"CARD_TXN"}),
            key_path="card_id",
            window_mins=10,
            include_current=False,
            empty_value=0,
        ),
        # f.card_max_120m (INCLUDE CURRENT, empty=None)
        FeatureSpec(
            name="f.card_max_120m",
            agg="max",
            types=frozenset({"CARD_TXN"}),
            key_path="card_id",
            window_mins=120,
            include_current=True,
            value_path="amount",
            empty_value=None,
        ),
        FeatureSpec(
            name="f.card_max_30m",
            agg="max",
            types=frozenset({"CARD_TXN"}),
            key_path="card_id",
            window_mins=30,
            include_current=False,
            value_path="amount",
            empty_value=None,
        ),
        FeatureSpec(
            name="f.card_txn_15m",
            agg="count",
            types=frozenset({"CARD_TXN"}),
            key_path="card_id",
            window_mins=15,
            include_current=False,
            empty_value=0,
        ),
        # 9-11. MFS cashout features
        FeatureSpec(
            name="f.cash_count_60m",
            agg="count",
            types=frozenset({"MFS_CASHOUT"}),
            key_path="customer.id",
            window_mins=60,
            include_current=False,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.cash_max_45m",
            agg="max",
            types=frozenset({"MFS_CASHOUT"}),
            key_path="account_id",
            window_mins=45,
            include_current=False,
            value_path="amount",
            empty_value=None,
        ),
        FeatureSpec(
            name="f.cashouts_10m",
            agg="count",
            types=frozenset({"MFS_CASHOUT"}),
            key_path="account_id",
            window_mins=10,
            include_current=False,
            empty_value=0,
        ),
        # 12. f.cp_senders_30m (INCLUDE CURRENT)
        FeatureSpec(
            name="f.cp_senders_30m",
            agg="distinct",
            types=frozenset({"TRANSFER"}),
            key_path="counterparty.account_id",
            window_mins=30,
            include_current=True,
            value_path="account_id",
            empty_value=0,
        ),
        # 13. f.cust_amt_60m
        FeatureSpec(
            name="f.cust_amt_60m",
            agg="sum",
            types=frozenset({"TRANSFER", "LOGIN"}),
            key_path="customer.id",
            window_mins=60,
            include_current=False,
            value_path="amount",
            empty_value=0,
        ),
        # 14-17. device features
        FeatureSpec(
            name="f.dev_big_60m",
            agg="count",
            types=frozenset({"TRANSFER", "MFS_CASHOUT"}),
            key_path="device_id",
            window_mins=60,
            include_current=False,
            predicate=_pred_amt_gte_10000,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.dev_fail_30m",
            agg="count",
            types=frozenset({"LOGIN"}),
            key_path="device_id",
            window_mins=30,
            include_current=False,
            predicate=_pred_login_fail,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.dev_people_60m",
            agg="distinct",
            types=frozenset({"LOGIN", "TRANSFER"}),
            key_path="device_id",
            window_mins=60,
            include_current=False,
            value_path="customer.id",
            empty_value=0,
        ),
        FeatureSpec(
            name="f.devices_60m",
            agg="distinct",
            types=frozenset({"LOGIN"}),
            key_path="customer.id",
            window_mins=60,
            include_current=False,
            value_path="device_id",
            empty_value=0,
        ),
        # 18-22. failed login features
        FeatureSpec(
            name="f.failed_25m",
            agg="count",
            types=frozenset({"LOGIN"}),
            key_path="customer.id",
            window_mins=25,
            include_current=False,
            predicate=_pred_login_fail,
            empty_value=0,
        ),
        *[
            FeatureSpec(
                name=f"f.failed_logins_{n}m",
                agg="count",
                types=frozenset({"LOGIN"}),
                key_path="customer.id",
                window_mins=n,
                include_current=False,
                predicate=_pred_login_fail,
                empty_value=0,
            )
            for n in (20, 30, 45, 60)
        ],
        # 23-25. latest field features
        FeatureSpec(
            name="f.last_memo",
            agg="latest",
            types=frozenset({"TRANSFER"}),
            key_path="account_id",
            include_current=False,
            value_path="memo",
            empty_value=None,
        ),
        FeatureSpec(
            name="f.last_out_memo",
            agg="latest",
            types=frozenset({"TRANSFER", "MFS_CASHOUT"}),
            key_path="account_id",
            include_current=False,
            value_path="memo",
            empty_value=None,
        ),
        FeatureSpec(
            name="f.last_reset_method",
            agg="latest",
            types=frozenset({"PASSWORD_RESET"}),
            key_path="customer.id",
            include_current=False,
            value_path="method",
            empty_value=None,
        ),
        # 26-31. mins_since features
        FeatureSpec(
            name="f.mins_since_device_change",
            agg="mins_since",
            types=frozenset({"DEVICE_CHANGE"}),
            key_path="customer.id",
            empty_value=None,
        ),
        FeatureSpec(
            name="f.mins_since_fail",
            agg="mins_since",
            types=frozenset({"LOGIN"}),
            key_path="customer.id",
            predicate=_pred_login_fail,
            empty_value=None,
        ),
        FeatureSpec(
            name="f.mins_since_login",
            agg="mins_since",
            types=frozenset({"LOGIN"}),
            key_path="customer.id",
            predicate=_pred_login_ok,
            empty_value=None,
        ),
        FeatureSpec(
            name="f.mins_since_out",
            agg="mins_since",
            types=OUTGOING_TYPES,
            key_path="account_id",
            empty_value=None,
        ),
        FeatureSpec(
            name="f.mins_since_reset",
            agg="mins_since",
            types=frozenset({"PASSWORD_RESET"}),
            key_path="customer.id",
            empty_value=None,
        ),
        FeatureSpec(
            name="f.mins_since_sim_swap",
            agg="mins_since",
            types=frozenset({"SIM_SWAP"}),
            key_path="customer.id",
            empty_value=None,
        ),
        # 32. f.new_device
        FeatureSpec(
            name="f.new_device",
            agg="latest",
            types=frozenset({"DEVICE_CHANGE"}),
            key_path="customer.id",
            include_current=False,
            value_path="new_device_id",
            empty_value=None,
        ),
        # 33-38. out count features
        FeatureSpec(
            name="f.out_cnt_60m",
            agg="count",
            types=OUTGOING_TYPES,
            key_path="account_id",
            window_mins=60,
            include_current=False,
            empty_value=0,
        ),
        *[
            FeatureSpec(
                name=f"f.out_count_{n}m",
                agg="count",
                types=OUTGOING_TYPES,
                key_path="account_id",
                window_mins=n,
                include_current=False,
                empty_value=0,
            )
            for n in (10, 15, 20, 25, 30)
        ],
        # 39-44. out sum features
        FeatureSpec(
            name="f.out_new_sum_90m",
            agg="sum",
            types=frozenset({"TRANSFER"}),
            key_path="account_id",
            window_mins=90,
            include_current=False,
            value_path="amount",
            predicate=_pred_cp_first_seen_missing,
            empty_value=0,
        ),
        # f.out_sum_30m_inc (INCLUDE CURRENT)
        FeatureSpec(
            name="f.out_sum_30m_inc",
            agg="sum",
            types=OUTGOING_TYPES,
            key_path="account_id",
            window_mins=30,
            include_current=True,
            value_path="amount",
            empty_value=0,
        ),
        *[
            FeatureSpec(
                name=f"f.out_sum_{n}m",
                agg="sum",
                types=OUTGOING_TYPES,
                key_path="account_id",
                window_mins=n,
                include_current=False,
                value_path="amount",
                empty_value=0,
            )
            for n in (15, 30, 60, 90)
        ],
        # 45-47. payee sender distinct features
        FeatureSpec(
            name="f.payers_60m",
            agg="distinct",
            types=frozenset({"TRANSFER"}),
            key_path="counterparty.account_id",
            window_mins=60,
            include_current=False,
            value_path="account_id",
            empty_value=0,
        ),
        # f.senders_15m (INCLUDE CURRENT)
        FeatureSpec(
            name="f.senders_15m",
            agg="distinct",
            types=frozenset({"TRANSFER"}),
            key_path="counterparty.account_id",
            window_mins=15,
            include_current=True,
            value_path="account_id",
            empty_value=0,
        ),
        # f.senders_to_cp_60m (INCLUDE CURRENT)
        FeatureSpec(
            name="f.senders_to_cp_60m",
            agg="distinct",
            types=frozenset({"TRANSFER"}),
            key_path="counterparty.account_id",
            window_mins=60,
            include_current=True,
            value_path="account_id",
            empty_value=0,
        ),
        # 48-49. small_card & tr_max
        FeatureSpec(
            name="f.small_card_10m",
            agg="count",
            types=frozenset({"CARD_TXN"}),
            key_path="card_id",
            window_mins=10,
            include_current=False,
            predicate=_pred_amt_lte_100,
            empty_value=0,
        ),
        FeatureSpec(
            name="f.tr_max_60m",
            agg="max",
            types=frozenset({"TRANSFER"}),
            key_path="account_id",
            window_mins=60,
            include_current=False,
            value_path="amount",
            empty_value=None,
        ),
    ]
    result = {s.name: s for s in specs}
    assert len(result) == 49, f"Expected 49 features, got {len(result)}"
    return result


FEATURE_SPECS: dict[str, FeatureSpec] = _build_feature_specs()
FEATURE_KEYWORDS: frozenset[str] = frozenset(FEATURE_SPECS.keys())
ALL_KNOWN_KEYWORDS: frozenset[str] = EVENT_FIELD_KEYWORDS | BUILTIN_FACT_KEYWORDS | FEATURE_KEYWORDS


def compute_builtin_fact(
    name: str,
    event: dict[str, Any],
    ts: datetime,
    available_balance: int,
    confirmed_fraud_payees: set[str],
    history: list[HistoryEntry],
) -> Any:
    etype = event["type"]
    if etype not in MONEY_OUT_TYPES:
        return None

    if name == "account.balance":
        return available_balance

    if name == "txn.hour":
        return ts.hour

    if name == "txn.geo_is_home":
        geo = event.get("geo")
        if geo is None:
            return None
        home_geo = get_dotted(event, "customer.home_geo")
        if home_geo is None:
            return None
        return geo == home_geo

    if name == "txn.amount_pct_of_monthly_avg":
        amount = event["amount"]
        avg = event["customer"]["avg_monthly_out"]
        return (amount * 100) // max(1, avg)

    # Transfer-only built-ins
    if etype != "TRANSFER":
        return None

    cp = event["counterparty"]
    if name == "counterparty.is_new":
        return cp["first_seen"] is None

    if name == "counterparty.first_seen_days":
        fs = cp["first_seen"]
        if fs is None:
            return None
        fs_date = date.fromisoformat(fs)
        return (ts.date() - fs_date).days

    if name == "counterparty.confirmed_fraud":
        return cp["account_id"] in confirmed_fraud_payees

    if name == "counterparty.mins_since_beneficiary_add":
        cust_id = event["customer"]["id"]
        payee_id = cp["account_id"]
        for entry in reversed(history):
            pev = entry.event
            if (
                pev["type"] == "BENEFICIARY_ADD"
                and get_dotted(pev, "customer.id") == cust_id
                and get_dotted(pev, "beneficiary.account_id") == payee_id
            ):
                diff_secs = int((ts - entry.ts).total_seconds())
                return diff_secs // 60
        return None

    return None


def compute_feature(
    name: str,
    event: dict[str, Any],
    ts: datetime,
    history: list[HistoryEntry],
) -> Any:
    spec = FEATURE_SPECS.get(name)
    if spec is None:
        return None

    # Grouping key on current event MUST exist, else missing (None, never 0)
    curr_key = get_dotted(event, spec.key_path)
    if curr_key is None:
        return None
    curr_key_tag = _strict_type_tag(curr_key)

    if spec.agg == "latest":
        # Check ONLY the single latest earlier matching event; no fallback further back
        for entry in reversed(history):
            pev = entry.event
            if pev["type"] not in spec.types:
                continue
            pkey = get_dotted(pev, spec.key_path)
            if pkey is None or _strict_type_tag(pkey) != curr_key_tag:
                continue
            if spec.predicate is not None and not spec.predicate(pev):
                continue
            return get_dotted(pev, spec.value_path) if spec.value_path else None
        return None

    if spec.agg == "mins_since":
        for entry in reversed(history):
            pev = entry.event
            if pev["type"] not in spec.types:
                continue
            pkey = get_dotted(pev, spec.key_path)
            if pkey is None or _strict_type_tag(pkey) != curr_key_tag:
                continue
            if spec.predicate is not None and not spec.predicate(pev):
                continue
            diff_secs = int((ts - entry.ts).total_seconds())
            return diff_secs // 60
        return None

    # Windowed aggregations: [t - W*60, t] inclusive on both ends
    window_secs = (spec.window_mins or 0) * 60
    matching_events: list[dict[str, Any]] = []

    for entry in history:
        pev = entry.event
        if pev["type"] not in spec.types:
            continue
        diff_secs = (ts - entry.ts).total_seconds()
        if diff_secs < 0 or diff_secs > window_secs:
            continue
        pkey = get_dotted(pev, spec.key_path)
        if pkey is None or _strict_type_tag(pkey) != curr_key_tag:
            continue
        if spec.predicate is not None and not spec.predicate(pev):
            continue
        matching_events.append(pev)

    if spec.include_current:
        if event["type"] in spec.types and (spec.predicate is None or spec.predicate(event)):
            matching_events.append(event)

    if spec.agg == "count":
        return len(matching_events)

    if spec.agg == "sum":
        total = 0
        for mev in matching_events:
            v = get_dotted(mev, spec.value_path) if spec.value_path else None
            if is_strict_int(v):
                total += v
        return total

    if spec.agg == "max":
        best: int | None = None
        for mev in matching_events:
            v = get_dotted(mev, spec.value_path) if spec.value_path else None
            if is_strict_int(v):
                if best is None or v > best:
                    best = v
        return best

    if spec.agg == "distinct":
        seen: set[tuple[type, Any]] = set()
        for mev in matching_events:
            v = get_dotted(mev, spec.value_path) if spec.value_path else None
            if v is not None:
                seen.add(_strict_type_tag(v))
        return len(seen)

    return None


def resolve_fact(
    keyword: str,
    event: dict[str, Any],
    ts: datetime,
    available_balance: int,
    confirmed_fraud_payees: set[str],
    history: list[HistoryEntry],
    cache: dict[str, Any],
) -> Any:
    if keyword in cache:
        return cache[keyword]

    if keyword.startswith("event."):
        val = get_dotted(event, keyword[6:]) if keyword in EVENT_FIELD_KEYWORDS else None
    elif keyword in BUILTIN_FACT_KEYWORDS:
        val = compute_builtin_fact(
            keyword, event, ts, available_balance, confirmed_fraud_payees, history
        )
    elif keyword in FEATURE_SPECS:
        val = compute_feature(keyword, event, ts, history)
    else:
        # Anything not in the keyword table counts as missing
        val = None

    cache[keyword] = val
    return val

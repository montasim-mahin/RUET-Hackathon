from __future__ import annotations

import json
import re
from datetime import date, datetime
from typing import Any

VALID_EVENT_TYPES: frozenset[str] = frozenset({
    "ANALYST_VERDICT",
    "BENEFICIARY_ADD",
    "BILL_PAY",
    "CARD_TXN",
    "DEVICE_CHANGE",
    "LOGIN",
    "MFS_CASHOUT",
    "PASSWORD_RESET",
    "REMITTANCE_IN",
    "RULES_UPDATE",
    "SALARY_CREDIT",
    "SESSION_END",
    "SESSION_START",
    "SIM_SWAP",
    "TRANSFER",
})

MONEY_IN_TYPES: frozenset[str] = frozenset({"SALARY_CREDIT", "REMITTANCE_IN"})
MONEY_OUT_TYPES: frozenset[str] = frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"})
MONEY_TYPES: frozenset[str] = MONEY_IN_TYPES | MONEY_OUT_TYPES

VALID_RAILS: frozenset[str] = frozenset({"NPSB", "BEFTN", "RTGS", "INTERNAL"})
VALID_ENTRY_MODES: frozenset[str] = frozenset({"ONLINE", "POS"})
VALID_VERDICTS: frozenset[str] = frozenset({"FRAUD", "LEGIT"})
VALID_SEGMENTS: frozenset[str] = frozenset({
    "STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL",
})
VALID_AGE_BANDS: frozenset[str] = frozenset({"18-25", "26-35", "36-45", "46-59", "60+"})

_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+06:00$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ValidationError(Exception):
    def __init__(self, code: str, status: int = 400) -> None:
        super().__init__(code)
        self.code = code
        self.status = status


def is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def parse_dhaka_ts(v: Any) -> datetime:
    if not isinstance(v, str) or not _TS_RE.match(v):
        raise ValidationError("INVALID_FIELD")
    try:
        return datetime.fromisoformat(v)
    except ValueError as exc:
        raise ValidationError("INVALID_FIELD") from exc


def parse_iso_date(v: Any) -> date:
    if not isinstance(v, str) or not _DATE_RE.match(v):
        raise ValidationError("INVALID_FIELD")
    try:
        return date.fromisoformat(v)
    except ValueError as exc:
        raise ValidationError("INVALID_FIELD") from exc


def _require_key(obj: dict[str, Any], key: str, allow_null: bool = False) -> Any:
    if key not in obj:
        raise ValidationError("MISSING_FIELD")
    val = obj[key]
    if val is None and not allow_null:
        raise ValidationError("MISSING_FIELD")
    return val


def _require_str(obj: dict[str, Any], key: str) -> str:
    val = _require_key(obj, key)
    if not isinstance(val, str):
        raise ValidationError("INVALID_FIELD")
    return val


def _require_pos_int(obj: dict[str, Any], key: str) -> int:
    val = _require_key(obj, key)
    if not is_strict_int(val) or val <= 0:
        raise ValidationError("INVALID_FIELD")
    return val


def _require_nonneg_int(obj: dict[str, Any], key: str) -> int:
    val = _require_key(obj, key)
    if not is_strict_int(val) or val < 0:
        raise ValidationError("INVALID_FIELD")
    return val


def _require_enum(obj: dict[str, Any], key: str, allowed: frozenset[str]) -> str:
    val = _require_str(obj, key)
    if val not in allowed:
        raise ValidationError("INVALID_FIELD")
    return val


def _validate_customer(obj: dict[str, Any]) -> None:
    cust = _require_key(obj, "customer")
    if not isinstance(cust, dict):
        raise ValidationError("INVALID_FIELD")
    _require_str(cust, "id")
    _require_enum(cust, "segment", VALID_SEGMENTS)
    _require_enum(cust, "age_band", VALID_AGE_BANDS)
    _require_nonneg_int(cust, "account_age_days")
    _require_nonneg_int(cust, "last_active_days")
    _require_nonneg_int(cust, "avg_monthly_out")
    _require_str(cust, "home_geo")


def _validate_optional_memo(obj: dict[str, Any]) -> None:
    if "memo" in obj and obj["memo"] is not None:
        if not isinstance(obj["memo"], str):
            raise ValidationError("INVALID_FIELD")


def _validate_counterparty(obj: dict[str, Any]) -> None:
    cp = _require_key(obj, "counterparty")
    if not isinstance(cp, dict):
        raise ValidationError("INVALID_FIELD")
    _require_str(cp, "account_id")
    _require_str(cp, "bank")
    _require_str(cp, "name")
    first_seen = _require_key(cp, "first_seen", allow_null=True)
    if first_seen is not None:
        parse_iso_date(first_seen)


def _validate_beneficiary(obj: dict[str, Any]) -> None:
    ben = _require_key(obj, "beneficiary")
    if not isinstance(ben, dict):
        raise ValidationError("INVALID_FIELD")
    _require_str(ben, "account_id")
    _require_str(ben, "bank")
    _require_str(ben, "name")


def _validate_merchant(obj: dict[str, Any]) -> None:
    m = _require_key(obj, "merchant")
    if not isinstance(m, dict):
        raise ValidationError("INVALID_FIELD")
    _require_str(m, "id")
    _require_str(m, "category")
    _require_str(m, "country")


def _validate_config(obj: dict[str, Any]) -> None:
    cfg = _require_key(obj, "config")
    if not isinstance(cfg, dict):
        raise ValidationError("INVALID_FIELD")
    parse_dhaka_ts(_require_key(cfg, "night_start"))
    parse_dhaka_ts(_require_key(cfg, "night_end"))
    _require_nonneg_int(cfg, "hold_capacity_per_hour")
    _require_nonneg_int(cfg, "gap_timeout_ms")
    accounts = _require_key(cfg, "accounts")
    if not isinstance(accounts, list):
        raise ValidationError("INVALID_FIELD")
    for acc in accounts:
        if not isinstance(acc, dict):
            raise ValidationError("INVALID_FIELD")
        _require_str(acc, "account_id")
        _require_str(acc, "customer_id")
        _require_nonneg_int(acc, "balance")
    rules = _require_key(cfg, "rules")
    if not isinstance(rules, dict):
        raise ValidationError("INVALID_FIELD")


def parse_raw_json(raw_body: bytes) -> dict[str, Any]:
    try:
        text = raw_body.decode("utf-8")
        data = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidationError("MALFORMED_JSON") from exc
    if not isinstance(data, dict):
        raise ValidationError("MALFORMED_JSON")
    return data


def validate_event(
    event: dict[str, Any],
    known_sessions: set[str],
    session_accounts_lookup: Any,
) -> datetime:
    """Validate event strictly in spec order. Returns parsed `ts`.

    Raises ValidationError(code, 400) without mutating any state.
    """
    # 1. Envelope presence (MISSING_FIELD)
    session_id = _require_key(event, "session_id")
    seq = _require_key(event, "seq")
    etype = _require_key(event, "type")
    ts_raw = _require_key(event, "ts")
    received_at_raw = _require_key(event, "received_at")

    # 2. Envelope types/values
    if not isinstance(session_id, str) or not session_id:
        raise ValidationError("INVALID_FIELD")
    if not is_strict_int(seq) or seq < 1:
        raise ValidationError("INVALID_FIELD")
    if not isinstance(etype, str):
        raise ValidationError("INVALID_FIELD")
    if etype not in VALID_EVENT_TYPES:
        raise ValidationError("UNKNOWN_TYPE")

    ts = parse_dhaka_ts(ts_raw)
    rec_ts = parse_dhaka_ts(received_at_raw)
    if rec_ts < ts:
        raise ValidationError("INVALID_FIELD")

    # 3. Session existence
    if etype != "SESSION_START" and session_id not in known_sessions:
        raise ValidationError("UNKNOWN_SESSION")
    if etype == "SESSION_START" and seq != 1:
        raise ValidationError("INVALID_FIELD")

    # 4. Type-specific fields
    if etype == "SESSION_START":
        _validate_config(event)
    elif etype == "SESSION_END":
        pass
    elif etype == "RULES_UPDATE":
        rules = _require_key(event, "rules")
        if not isinstance(rules, dict):
            raise ValidationError("INVALID_FIELD")
    elif etype == "ANALYST_VERDICT":
        _require_pos_int(event, "ref_seq")
        _require_enum(event, "verdict", VALID_VERDICTS)
    elif etype == "LOGIN":
        _validate_customer(event)
        _require_str(event, "device_id")
        _require_str(event, "geo")
        success = _require_key(event, "success")
        if not isinstance(success, bool):
            raise ValidationError("INVALID_FIELD")
    elif etype == "DEVICE_CHANGE":
        _validate_customer(event)
        _require_str(event, "old_device_id")
        _require_str(event, "new_device_id")
    elif etype == "SIM_SWAP":
        _validate_customer(event)
    elif etype == "PASSWORD_RESET":
        _validate_customer(event)
        _require_str(event, "device_id")
        _require_str(event, "method")
    elif etype == "BENEFICIARY_ADD":
        _validate_customer(event)
        _validate_beneficiary(event)
    elif etype == "SALARY_CREDIT":
        _validate_customer(event)
        _require_str(event, "account_id")
        _require_pos_int(event, "amount")
        _require_str(event, "source")
    elif etype == "REMITTANCE_IN":
        _validate_customer(event)
        _require_str(event, "account_id")
        _require_pos_int(event, "amount")
        _require_str(event, "source_country")
    elif etype == "TRANSFER":
        _validate_customer(event)
        _require_str(event, "account_id")
        _require_pos_int(event, "amount")
        _require_enum(event, "rail", VALID_RAILS)
        _require_str(event, "device_id")
        _require_str(event, "geo")
        _validate_counterparty(event)
        _validate_optional_memo(event)
    elif etype == "MFS_CASHOUT":
        _validate_customer(event)
        _require_str(event, "account_id")
        _require_pos_int(event, "amount")
        _require_str(event, "agent_id")
        _require_str(event, "geo")
        _validate_optional_memo(event)
    elif etype == "CARD_TXN":
        _validate_customer(event)
        _require_str(event, "account_id")
        _require_pos_int(event, "amount")
        _require_str(event, "card_id")
        _validate_merchant(event)
        _require_enum(event, "entry_mode", VALID_ENTRY_MODES)
    elif etype == "BILL_PAY":
        _validate_customer(event)
        _require_str(event, "account_id")
        _require_pos_int(event, "amount")
        _require_str(event, "biller_category")

    # 5. Account existence check for money events
    if etype in MONEY_TYPES:
        accounts = session_accounts_lookup(session_id)
        if accounts is not None:
            if event["account_id"] not in accounts:
                raise ValidationError("UNKNOWN_ACCOUNT")
            if etype == "TRANSFER" and event["rail"] == "INTERNAL":
                cp_acc = event["counterparty"]["account_id"]
                if cp_acc not in accounts:
                    raise ValidationError("UNKNOWN_ACCOUNT")

    return ts

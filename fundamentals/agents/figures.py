"""Figure references: the synthesis agent writes {F12}, code writes the digits.

`annotate` returns a copy of the analyst bundle in which every figure reads {F12|62.3%}, plus the catalogue {id: text}.
`render` swaps references in the model's prose back to the catalogued text, so a referenced figure cannot be mistyped,
converted or invented.
"""
from __future__ import annotations

import re
from typing import Any

CURRENCY = "$€£₹¥"
_BODY = (rf"[{CURRENCY}]?\d+(?:,\d{{3}})*(?:\.\d+)?"
         r"(?:\s?%|x\b|\s?(?:trillion|billion|million|bn)\b|\s?[KMBT]\b)?")
NUMBER = re.compile(rf"(?<![\w.]){_BODY}", re.I)
_SIGNED = re.compile(rf"(?:(?<![\w.])[-−–+])?(?<![\w.]){_BODY}", re.I)
_REF = re.compile(r"\{\s*(F\d+)\s*(?:\|[^{}]*)?\}")
_UNIT_AFTER = re.compile(r"^(?:\s?(?:trillion|billion|million|bn)\b|%|x\b|[KMBT]\b)", re.I)

SKIP_KEYS = {"ticker", "today", "as_of", "published_at", "newest", "oldest", "computed_signals"}
_PERCENT_KEYS = {"implied_upside", "dcf_base_upside", "peers_mid_upside", "model_wacc", "market_implied_wacc", "model_growth", "market_implied_growth"}
_MONEY_KEYS = {"price", "dcf_bear", "dcf_base", "dcf_bull", "peers_low", "peers_mid", "peers_high",
               "fair_value_central", "fair_value_low", "fair_value_high"}


def _significant(token: str) -> bool:
    """Has a unit, a currency symbol or a decimal point. Bare integers (counts, years) are left alone."""
    return bool(re.search(rf"[{CURRENCY}.]|%|(?:x|trillion|billion|million|bn|[KMBT])$", token, re.I))


def format_value(key: str, value: float, currency: str = "") -> str:
    if key in _PERCENT_KEYS:
        return f"{value * 100:.1f}%"
    if key in _MONEY_KEYS:
        return f"{value:,.2f}{' ' + currency if currency else ''}"
    return f"{round(value, 4):g}"


def annotate(bundle: dict) -> tuple[dict, dict[str, str]]:
    catalogue: dict[str, str] = {}
    ids: dict[str, str] = {}

    def ref(display: str) -> str:
        if display not in ids:
            ids[display] = f"F{len(ids) + 1}"
            catalogue[ids[display]] = display
        return f"{{{ids[display]}|{display}}}"

    def walk(x: Any, key: str = "", currency: str = "") -> Any:
        if isinstance(x, dict):
            currency = x.get("currency") or currency
            return {k: (v if k in SKIP_KEYS else walk(v, k, currency)) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v, key, currency) for v in x]
        if isinstance(x, str):
            return _SIGNED.sub(lambda m: ref(m.group(0)) if _significant(m.group(0)) else m.group(0), x)
        if isinstance(x, float):
            return ref(format_value(key, x, currency))
        return x

    return walk(bundle), catalogue


def render(text: str, catalogue: dict[str, str]) -> tuple[str, list[str]]:
    """Replace references with their figures. Returns (text, unknown ids). Repeated signs or units are not doubled."""
    unknown: list[str] = []
    out, pos = "", 0
    for m in _REF.finditer(text):
        out += text[pos:m.start()]
        pos = m.end()
        shown = catalogue.get(m.group(1))
        if shown is None:
            unknown.append(m.group(1))
            out += "[figure unavailable]"
            continue
        while shown and shown[0] in CURRENCY + "-−–+" and out.endswith(shown[0]):
            shown = shown[1:]                                      # "₹{F1}" where F1 is already "₹692.0B"
        out += shown
        unit = _UNIT_AFTER.match(text[pos:])
        if unit and re.search(r"(%|x|trillion|billion|million|bn|[KMBT])$", shown, re.I):
            pos += unit.end()                                      # "{F1}%" or "{F1} billion"
    return out + text[pos:], unknown

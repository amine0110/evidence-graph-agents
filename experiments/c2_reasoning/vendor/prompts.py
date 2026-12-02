"""Prompt texts and the user-message renderer (protocol §4.2). Vendored for C2: neutral prompt only.

Every system message is fixed here and hashed into config/FREEZE.json; nothing else may change them.
"""
from __future__ import annotations

import hashlib


LABELS = ("DISINFORMATION", "NOT_DISINFORMATION")

# VLDBench definitions copied verbatim (Raza et al., arXiv:2502.11361v5 §3.2), class tokens frozen as
# DISINFORMATION / NOT_DISINFORMATION. The instruction prioritises neither context nor internal knowledge.
# Identical bytes to the neutral M4b prompt of the earlier run (no trailing newline here; see FREEZE).
NEUTRAL = (
    "You are performing binary classification of a news title. Use the following dataset label definitions: "
    "DISINFORMATION: An item is labeled Likely Disinformation only when a verifiably false claim or manipulated "
    "element is present and that same element is used to persuade the reader. NOT_DISINFORMATION: Otherwise it is "
    "labeled Unlikely Disinformation (no verifiably false claim/manipulated element used to persuade). Return exactly "
    "one JSON object with one field named label. The value must be either DISINFORMATION or NOT_DISINFORMATION. "
    "Do not provide an explanation or additional text."
)

SYSTEMS = {"neutral": NEUTRAL}

# Context fields per condition, always in this order (§4.2, Table 2). C8S/C9 are supplementary (§2.2).
FIELDS = {
    "C0": (),
    "C1": ("title",),
    "C2": ("title", "label"),
    "C3": ("title", "rate"),
    "C4": ("title", "date"),
    "C5": ("title", "label", "rate"),
    "C6": ("title", "label", "date"),
    "C7": ("title", "rate", "date"),
    "C8": ("title", "label", "rate", "date"),
    "C8S": ("title", "label", "rate", "date", "similarity"),
    "C9": ("title", "label", "rate", "date", "similarity", "relation"),
}


def sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def fmt_rate(rs: float) -> str:
    return f"{100.0 * rs:.1f}%"


def record(ctx: dict, fields: tuple[str, ...], style: str) -> str:
    """One context record. Absent fields are omitted, never written as zero (§4.2)."""
    parts = []
    if style == "m4c":  # the earlier run's field names, kept so the M4c policy prompt reads as before
        names = {"title": "title", "label": "label", "rate": "rate", "date": "date",
                 "similarity": "similarity", "relation": "relation"}
    else:
        names = {"title": "title", "label": "verification label", "rate": "source disinformation rate",
                 "date": "publication date", "similarity": "human similarity to the target (0 = unrelated, 1 = same story)",
                 "relation": "relation to the target"}
    for f in fields:
        if f == "title":
            parts.append(f"{names[f]}: {ctx['title']}")
        elif f == "label":
            parts.append(f"{names[f]}: {LABELS[0] if ctx['yi'] == 1 else LABELS[1]}")
        elif f == "rate":
            if ctx.get("rs") is not None and ctx.get("ns", 0) > 0:
                parts.append(f"{names[f]}: {fmt_rate(ctx['rs'])}")
        elif f == "date":
            if ctx.get("date"):
                parts.append(f"{names[f]}: {ctx['date']}")
        elif f == "similarity":
            parts.append(f"{names[f]}: {ctx['sim']:.2f}")
        elif f == "relation":
            parts.append(f"{names[f]}: {ctx['relation']}")
        else:
            raise ValueError(f)
    return "; ".join(parts)


def user_message(target_title: str, contexts: list[dict], fields: tuple[str, ...], style: str) -> str:
    head, tail = ("REFERENCE title", "Classify the REFERENCE title.") if style == "m4c" else \
                 ("Target title", "Classify the target title.")
    lines = [f"{head}: {target_title}"]
    if not fields or not contexts:
        lines.append("Context records: NONE")
    else:
        lines.append("Context records:")
        lines += [f"{i}. {record(c, fields, style)}" for i, c in enumerate(contexts, 1)]
    lines.append(tail)
    return "\n".join(lines)

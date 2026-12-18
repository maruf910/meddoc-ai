"""The regex extractor -- the baseline that every other approach must beat.

This is deliberately *not* a toy. In production claims processing, regex
rules for well-known form layouts are genuinely competitive: they are
deterministic, auditable, instant, and free. An insurer that knows its own
form layout will always have regexes for it.

So the honest question this module answers is: **where do regexes break?**
Not "can regexes work" -- they can -- but "what is the cost of the layouts
you did not anticipate". The answer, measured in M3, is: multi-column forms
and OCR noise break them, and a language model breaks them less.

Design notes
------------
The extractor works on the OCR result, not the raw image, because that is
what the pipeline has. It uses **both** ``text`` (the engine's natural
reading order) and ``words`` (for evidence boxes).

Every pattern is anchored to a label ("Patient:", "MRN:", ...) rather than
to a position, so a document with a different layout still works as long as
the labels are present. That is the key property: label-anchored parsing is
layout-independent, which is most of what makes regex viable here.
"""

from __future__ import annotations

import re
from datetime import date

from meddoc.extract.schemas import (
    ExtractedBilledItem,
    ExtractedClaim,
    ExtractedLab,
    ExtractedLabResult,
)
from meddoc.ocr.base import BoundingBox, OcrResult

# --------------------------------------------------------------------------
# Label patterns
# --------------------------------------------------------------------------
#
# Two lessons are baked into these patterns, and both came from measuring
# against real OCR output rather than clean text:
#
# 1. **The colon is optional.** Tesseract frequently drops the ":" after a
#    label ("Patient Dr Katherine Cross" instead of "Patient: Dr Katherine
#    Cross"). A pattern that requires the colon matches *nothing* on OCR
#    text and everything on clean text -- the worst possible failure, since
#    it looks perfect in unit tests.
#
# 2. **A value ends at the next label, not at the end of the line.** The
#    lab report is a two-column layout, so OCR merges "Patient: X" and
#    "MRN: Y" onto one line: "Patient Dr Katherine Cross MRN MRN545447".
#    A greedy "capture to end of line" would swallow the MRN into the
#    patient name. So each pattern stops when it sees the next label.

# A separator between a label and its value: an optional colon or dash.
_SEP = r"\s*[:\-]?\s*"

# Labels that can follow a value on the same (merged) line.
_LAB_LABELS = (
    r"MRN|Member(?:\s+[I1l]\s*[DO0])?|Claim\s+[I1l]\s*[DO0]|"
    r"Report\s+Date|Claim\s+Date|Ordering\s+Provider|Provider|Results|Diagnosis"
)


def _value_pattern(label: str, value: str) -> re.Pattern[str]:
    """Build a pattern that captures ``value`` after ``label``.

    The value is non-greedy and stops before any other known label, so a
    merged two-column line does not bleed one field into the next.

    The label that *starts* the match is excluded from the lookahead, or
    "Member Name: Jean Warren" would stop immediately at its own label
    and capture an empty value.
    """
    return re.compile(
        # The \b matters: without it, "Patient" matches inside
        # "Outpatient" and the extractor reads the form's header line
        # as a patient name.
        rf"\b(?:{label}){_SEP}(?P<value>{value})"
        rf"(?=\s+(?!(?:{label})\b)(?:{_LAB_LABELS})\b|$)",
        re.IGNORECASE | re.MULTILINE,
    )


# A person's name: letters, spaces, hyphens, apostrophes, and the honorific
# prefixes that appear in the synthetic data ("Dr", "Mrs", "Mr").
_NAME = r"[A-Za-z][A-Za-z .'\-]*"

_PATIENT = _value_pattern(r"Member\s+Name|Patient", _NAME)
_MRN = re.compile(r"\bMRN\s*[:\-]?\s*(?P<value>MRN\d+)", re.IGNORECASE)
# OCR routinely confuses a capital "I" with a digit "1" in small-caps
# labels ("Member 1D" for "Member ID"). We accept both spellings.
_MEMBER_ID = re.compile(
    r"\bMember\s+[I1l]\s*[DO0]\s*[:\-=]?\s*(?P<value>MEM\d+)", re.IGNORECASE
)
_CLAIM_ID = re.compile(r"\bClaim\s+[I1l]\s*[DO0]\s*[:\-]?\s*(?P<value>C-\d+)", re.IGNORECASE)
_REPORT_DATE = re.compile(
    r"Report\s+Date\s*[:\-]?\s*(?P<value>\d{4}-\d{2}-\d{2})", re.IGNORECASE
)
_CLAIM_DATE = re.compile(
    r"Claim\s+Date\s*[:\-]?\s*(?P<value>\d{4}-\d{2}-\d{2})", re.IGNORECASE
)
_PROVIDER = _value_pattern(r"Ordering\s+Provider|Provider", r"[A-Za-z][A-Za-z .'\-&]*")
_TOTAL = re.compile(
    r"Total\s+Claim\s+Amount\s*\(AED\)\s*[:\-]?\s*(?P<value>[\d,]+\.?\d*)", re.IGNORECASE
)

# A lab result line, in the three layouts we render:
#
#   plain        "ESR: 33 mm/hr   Flag: H"
#   two_column   "Serum Iron             103 ug/dL  [H]"
#   table        "Serum Creatinine 0.98 mg/dL N 0.6 - 1.2"
#
# The regex captures: name, value, unit, flag -- and tolerates the layout
# differences by making the unit and flag optional and separately ordered.
_RESULT_LINE = re.compile(
    r"^[\s|]*"
    r"(?P<test>[A-Za-z][A-Za-z0-9 .\-/&]*?)[\s|:]*"
    r"(?P<value>-?\d+(?:\.\d+)?|Not\s+Detected|Detected|Negative|Positive|Normal)\s*"
    r"(?P<unit>[a-zA-Z/%µ°][a-zA-Z0-9/µ°%]*)?\s*"
    # The table layout puts a bare "-" separator between the value and the
    # flag when the value is a word ("Chest X-Ray Negative - N 0 - 0").
    r"(?:[-–]\s*)?"
    r"(?:(?:Flag\s*[:\-]\s*)?[\[\(]?(?P<flag>H{1,2}|L{1,2}|N|CRIT)\b[\]\)]?)?"
    r"(?:\s+(?P<ref>\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?))?\s*$",
    re.MULTILINE,
)

# A billed item line: "LAB-CBC Complete Blood Count 832.26" or
# "PROC-CT-ABDOMEN CT Abdomen 1200.00". Both lab tests and procedures
# can be billed, so the code prefix is open.
#
# The table is drawn with vertical column rules, and OCR renders those
# rules as "|" wherever it likes: before the code, between the code and
# the name, or after the amount. It also sprinkles stray "." after a
# code. The pattern has to shrug all of that off, so we allow pipes as
# separators anywhere between the three fields.
_BILLED_LINE = re.compile(
    r"^[\s|]*"
    r"(?P<code>[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+)[\s.:|]*"
    r"(?P<name>[A-Za-z][A-Za-z0-9 .\-/&']*?)[\s|]*"
    r"(?P<amount>[\d,]+\.?\d*)[\s|]*$",
    re.MULTILINE,
)

# The table header, which we must skip so it is not parsed as a result.
_TABLE_HEADER = re.compile(r"^Test\s+Result\s+Unit\s+Flag", re.IGNORECASE)

# Section markers.
_RESULTS_HEADER = re.compile(r"^RESULTS\s*$", re.MULTILINE)
_BILLED_HEADER = re.compile(r"^BILLED\s+ITEMS\s*$", re.MULTILINE)
_DIAGNOSIS_HEADER = re.compile(r"^DIAGNOSIS\s*$", re.MULTILINE)
_ITEM_HEADER = re.compile(r"^Item\s+Code\s+Description\s+Amount", re.IGNORECASE)

# The provider of the *claim* is the value on the "Provider:" line, but the
# lab report also has an "Ordering Provider:" line. We prefer the plain
# "Provider:" label for the claim form and "Ordering Provider:" for the lab.
_ORDERING_PROVIDER = re.compile(
    r"Ordering\s+Provider\s*[:\-]\s*(?P<value>.+?)\s*$", re.MULTILINE
)


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        return None


def _find_box(result: OcrResult, needle: str) -> BoundingBox | None:
    """Find the box of the word containing ``needle`` (evidence highlight)."""
    target = needle.strip().lower()
    if not target:
        return None
    for word in result.words:
        if target in word.text.lower():
            return word.box
    return None


def _section_lines(
    text: str,
    header_pattern: re.Pattern[str],
    skip_patterns: list[re.Pattern[str]] | None = None,
) -> list[str]:
    """Return the lines between a section header and the end of that section.

    A section runs from its header until a blank line. Two details matter
    and both were bugs first time round:

    * **Column headers are skipped, not terminators.** "BILLED ITEMS" is
      followed by "Item Code Description Amount (AED)" and *then* the
      items. Treating the column header as the end of the section
      produced zero items every time.
    * **A blank line ends the section only if we already have content.**
      Otherwise a header followed by a blank line would end it early.
    """
    skip_patterns = skip_patterns or []
    lines = text.splitlines()

    start = None
    for index, line in enumerate(lines):
        if header_pattern.match(line.strip()):
            start = index + 1
            break
    if start is None:
        return []

    section: list[str] = []
    for line in lines[start:]:
        stripped = line.strip()
        if not stripped:
            if section:
                break
            continue
        if any(p.match(stripped) for p in skip_patterns):
            continue
        section.append(stripped)
    return section


def extract_lab(result: OcrResult) -> ExtractedLab:
    """Pull the fields off a lab report using label-anchored regexes."""
    text = result.text
    lab = ExtractedLab(extractor="regex")

    # -- header fields ---------------------------------------------------
    patient_match = _PATIENT.search(text)
    if patient_match:
        lab.patient = patient_match.group("value").strip()
    else:
        lab.missing_fields.append("patient")

    mrn_match = _MRN.search(text)
    if mrn_match:
        lab.mrn = mrn_match.group("value").strip()
    else:
        lab.missing_fields.append("mrn")

    date_match = _REPORT_DATE.search(text)
    if date_match:
        lab.report_date = _parse_date(date_match.group("value"))
    if lab.report_date is None:
        lab.missing_fields.append("report_date")

    provider_match = _ORDERING_PROVIDER.search(text) or _PROVIDER.search(text)
    if provider_match:
        lab.provider = provider_match.group("value").strip()
    else:
        lab.missing_fields.append("provider")

    # -- results ---------------------------------------------------------
    section = _section_lines(text, _RESULTS_HEADER, skip_patterns=[_TABLE_HEADER])
    for line in section:
        match = _RESULT_LINE.match(line)
        if not match:
            continue
        test = match.group("test").strip()
        if not test or test.upper() == "RESULTS":
            continue
        lab.results.append(
            ExtractedLabResult(
                test=test,
                value=match.group("value").strip(),
                unit=(match.group("unit") or "").strip() or None,
                flag=match.group("flag"),
                box=_find_box(result, test),
            )
        )

    if not lab.results:
        lab.missing_fields.append("results")

    return lab


def extract_claim(result: OcrResult) -> ExtractedClaim:
    """Pull the fields off a claim form using label-anchored regexes."""
    text = result.text
    claim = ExtractedClaim(extractor="regex")

    claim_id_match = _CLAIM_ID.search(text)
    if claim_id_match:
        claim.claim_id = claim_id_match.group("value").strip()
    else:
        claim.missing_fields.append("claim_id")

    date_match = _CLAIM_DATE.search(text)
    if date_match:
        claim.claim_date = _parse_date(date_match.group("value"))
    if claim.claim_date is None:
        claim.missing_fields.append("claim_date")

    patient_match = _PATIENT.search(text)
    if patient_match:
        claim.patient = patient_match.group("value").strip()
    else:
        claim.missing_fields.append("patient")

    member_match = _MEMBER_ID.search(text)
    if member_match:
        claim.member_id = member_match.group("value").strip()
    else:
        claim.missing_fields.append("member_id")

    provider_match = _PROVIDER.search(text)
    if provider_match:
        claim.provider = provider_match.group("value").strip()
    else:
        claim.missing_fields.append("provider")

    # -- diagnosis -------------------------------------------------------
    diagnosis = _section_lines(text, _DIAGNOSIS_HEADER)
    if diagnosis:
        claim.diagnosis_text = diagnosis[0].strip()
    else:
        claim.missing_fields.append("diagnosis_text")

    # -- billed items ----------------------------------------------------
    items = _section_lines(text, _BILLED_HEADER, skip_patterns=[_ITEM_HEADER])
    for line in items:
        if line.lower().startswith("total"):
            break
        match = _BILLED_LINE.match(line)
        if not match:
            continue
        amount_raw = match.group("amount").replace(",", "")
        try:
            amount = float(amount_raw)
        except ValueError:
            amount = None
        claim.billed_items.append(
            ExtractedBilledItem(
                code=match.group("code").strip(),
                name=match.group("name").strip(),
                amount=amount,
                box=_find_box(result, match.group("code")),
            )
        )

    if not claim.billed_items:
        claim.missing_fields.append("billed_items")

    total_match = _TOTAL.search(text)
    if total_match:
        try:
            claim.total_amount = float(total_match.group("value").replace(",", ""))
        except ValueError:
            claim.total_amount = None

    return claim


def extract_claim_id(result: OcrResult) -> str | None:
    """Pull just the claim id -- used to route a document to its claim."""
    match = _CLAIM_ID.search(result.text)
    return match.group("value").strip() if match else None

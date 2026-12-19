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

# A separator between a label and its value: optional punctuation, plus
# the OCR junk that lands there. On the real scans the colon comes back
# as "=", "|", "©", "—", "_", "." or nothing at all ("Member ID ©
# MEM952054", "Member Name _ Dr Phillip Patel"). So the separator
# accepts a short run of non-alphanumeric characters. It never accepts
# a letter or digit -- that would eat the value itself.
_SEP = r"\s*[:\-_.|©—–=!]*\s*"

# The same idea, for the standalone patterns below: a short run of
# anything that is neither a letter, a digit, nor a line break.
_JUNK = r"[^A-Za-z0-9\n]{0,5}"

# Labels that can follow a value on the same (merged) line. Each one
# tolerates the OCR confusions actually seen in the scans: "Member 1D",
# "Member !D", "MemberID", "Ciaim ID", "Ciaim 1D".
_LAB_LABELS = (
    r"MRN|Member(?:\s*[I1l!|]\s*[DO0Pp])?|C[l1i]aim\s*[I1l!|]?\s*[DO0Pp]?|"
    r"Report\s+Date|C[l1i]aim\s+Date|Ordering\s+Provider|Provider|Results|Diagnosis"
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

# The small-caps label "Member ID" survives OCR as half a dozen
# spellings: "Member 1D", "Member !D", "MemberID", "Member ip",
# "Memberio". The confusion is always in the same two characters, so
# the label accepts the family rather than one spelling.
_MEMBER_LABEL = r"Member\s*[I1l!|i]\s*[DO0Pp]"
_CLAIM_LABEL = r"C[l1i]aim\s*[I1l!|i]?\s*[DO0Pp]?"
_MEMBER_ID = re.compile(rf"\b{_MEMBER_LABEL}{_JUNK}(?P<value>MEM\w+)", re.IGNORECASE)
_CLAIM_ID = re.compile(rf"\b{_CLAIM_LABEL}{_JUNK}(?P<value>C-\d+)", re.IGNORECASE)
_MRN = re.compile(rf"\bMRN{_JUNK}(?P<value>MRN[A-Za-z0-9]+)", re.IGNORECASE)
_REPORT_DATE = re.compile(rf"Report\s+Date{_JUNK}(?P<value>\d{{4}}-\d{{2}}-\d{{2}})", re.IGNORECASE)
_CLAIM_DATE = re.compile(
    rf"C[l1i]aim\s+Date{_JUNK}(?P<value>\d{{4}}-\d{{2}}-\d{{2}})", re.IGNORECASE
)
_PROVIDER = _value_pattern(r"Ordering\s+Provider|Provider", r"[A-Za-z][A-Za-z .'\-&]*")
_TOTAL = re.compile(
    # A space can replace a decimal point or a thousands separator in the
    # OCR ("1191 85", "1 180.31"), so the amount accepts spaces between
    # digit groups; ``_parse_amount`` decides what each space meant.
    rf"Total\s+Claim\s+Amount\s*\(AED\){_JUNK}(?P<value>\d[\d,.]*(?:[ \t]\d[\d,.]*)*)",
    re.IGNORECASE,
)

# OCR confusions in the numeric part of an identifier. The generator's
# ids are ``MEM`` + six digits and ``MRN`` + six digits, so the shape is
# fixed and known: a tail of the wrong length or with a non-digit is an
# OCR substitution, not a different id. Measured on the 100 scans, the
# confusions are "S" for "5", "Q" for "9" and "I" for "1"; a few scans
# also insert a stray "S" before the number ("MRNS507203").
_DIGIT_CONFUSIONS = str.maketrans(
    {"O": "0", "Q": "9", "S": "5", "I": "1", "l": "1", "B": "8", "Z": "2"}
)
_ID_TAIL_DIGITS = 6


def _fix_identifier(value: str) -> str:
    """Repair OCR digit confusions in an identifier's numeric tail.

    ``MEMS51155`` becomes ``MEM551155`` and ``MRNS507203`` becomes
    ``MRN507203``. The prefix (``MRN`` / ``MEM``) is never touched. A
    tail is only rewritten when the rewrite produces exactly the shape
    the generator draws (six digits) -- if the OCR produced genuine
    garbage ("MEMONIOA") we keep what it read rather than inventing an
    id.
    """
    if not value:
        return value
    prefix, tail = value[:3], value[3:]

    def as_digits(candidate: str) -> str | None:
        repaired = candidate.translate(_DIGIT_CONFUSIONS)
        if len(repaired) == _ID_TAIL_DIGITS and repaired.isdigit():
            return repaired
        return None

    for candidate in (tail, tail[1:] if len(tail) == _ID_TAIL_DIGITS + 1 else ""):
        if not candidate:
            continue
        fixed = as_digits(candidate)
        if fixed:
            return prefix + fixed
    return value


# A lab result line, in the three layouts we render:
#
#   plain        "ESR: 33 mm/hr   Flag: H"
#   two_column   "Serum Iron             103 ug/dL  [H]"
#   table        "Serum Creatinine 0.98 mg/dL N 0.6 - 1.2"
#
# The regex captures: name, value, unit, flag -- and tolerates the layout
# differences by making the unit and flag optional and separately ordered.
#
# OCR adds noise *between* the fields, so each gap accepts a short run of
# non-alphanumeric junk rather than only whitespace: measured on the
# scans, "Serum Urea: 13.3 mg/dL. Flag: N" (a period after the unit) and
# "ESR 9 mm/hr [N}" (a curly brace for a bracket) both failed the strict
# pattern and lost 140 of 776 result rows.
_RESULT_LINE = re.compile(
    r"^[\s|]*"
    r"(?P<test>[A-Za-z][A-Za-z0-9 .\-/&]*?)[\s|:]*"
    r"(?P<value>-?\d+(?:\.\d+)?|Not\s+Detected|Detected|Negative|Positive|Normal)\s*"
    r"(?P<unit>[a-zA-Z/%µ°][a-zA-Z0-9/µ°%]*)?"
    r"[^A-Za-z0-9\n]{0,5}"
    r"(?:(?:Flag\s*[:\-]\s*)?(?P<flag>H{1,2}|L{1,2}|N|CRIT)\b)?"
    r"[^A-Za-z0-9\n]{0,3}"
    r"(?:(?P<ref>\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?))?\s*$",
    re.MULTILINE,
)

# A billed item line: "LAB-CBC Complete Blood Count 832.26" or
# "PROC-CT-ABDOMEN CT Abdomen 1200.00". Both lab tests and procedures
# can be billed, so the code prefix is open.
#
# The table is drawn with vertical column rules, and OCR renders those
# rules as "|" wherever it likes -- plus a menagerie of punctuation
# noise measured on real scans: leading "-", "_", "(", "~"; a "_" or
# "—" between the code and the name; quotes around the name; a "»",
# "/" or "=" before the amount; a stray single character after it
# ("|", "i", "a", "}", "\"). So the pattern treats everything that is
# not a letter or digit as **junk** and allows short runs of it
# between the three meaningful fields, and a single stray token after
# the amount.
#
# The code is matched case-insensitively because OCR flips the case of
# a letter or two ("LAB-cBC", "LAB-CaC"); the captured value is
# upper-cased when the item is built. The decimal point also comes
# back as a comma on a few scans ("220,71"), so the amount accepts
# either and ``_parse_amount`` turns a comma-decimal into a float.
_BILLED_LINE = re.compile(
    r"^[^A-Za-z0-9\n]*"
    r"(?P<code>[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+)[^A-Za-z0-9\n]*"
    r"(?P<name>[A-Za-z][A-Za-z0-9 .\-/&']*?)[^A-Za-z0-9\n]*"
    r"(?P<amount>[\d,]+[.,]\d{2})"
    r"(?:\s*\S){0,2}\s*$",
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
_ORDERING_PROVIDER = re.compile(r"Ordering\s+Provider\s*[:\-]\s*(?P<value>.+?)\s*$", re.MULTILINE)


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        return None


def _parse_amount(value: str) -> float | None:
    """Parse a printed amount, tolerating the OCR's punctuation slips.

    The form prints ``220.71``. On a few scans OCR reads a separator as
    a space or a decimal point as a comma:

    * ``220,71`` -- a comma in the last two-digit group is a decimal
      point (a real thousands separator is followed by three digits:
      ``1,234.56``).
    * ``1191 85`` -- a space before two digits is a decimal point.
    * ``1 180.31`` -- a space between digit groups is a thousands
      separator.
    """
    if not value:
        return None
    cleaned = value.strip()
    if " " in cleaned:
        parts = cleaned.split()
        if len(parts) == 2 and parts[1].isdigit() and len(parts[1]) == 2:
            cleaned = f"{parts[0]}.{parts[1]}"
        else:
            cleaned = "".join(parts)
    if "," in cleaned and "." not in cleaned and re.search(r",\d{2}$", cleaned):
        cleaned = cleaned.replace(",", ".") if cleaned.count(",") == 1 else cleaned.replace(",", "")
    else:
        cleaned = cleaned.replace(",", "")
    try:
        return float(cleaned)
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


# Every top-level section heading on either document. A section stops
# when the next heading begins, even with no blank line in between --
# which is what happens when the DIAGNOSIS line is empty: the scan
# reads "DIAGNOSIS" immediately followed by "BILLED ITEMS". Without
# this terminator the empty diagnosis came back as the literal text
# "BILLED ITEMS", a wrong fact that then coded a policy schedule.
_SECTION_HEADERS = re.compile(r"^(?:RESULTS|BILLED\s+ITEMS|DIAGNOSIS)\s*$", re.MULTILINE)


def _section_lines(
    text: str,
    header_pattern: re.Pattern[str],
    skip_patterns: list[re.Pattern[str]] | None = None,
) -> list[str]:
    """Return the lines between a section header and the end of that section.

    A section runs from its header until the next section heading.

    Three details matter and all three were bugs first time round:

    * **Column headers are skipped, not terminators.** "BILLED ITEMS" is
      followed by "Item Code Description Amount (AED)" and *then* the
      items. Treating the column header as the end of the section
      produced zero items every time.
    * **Blank lines do not terminate a section.** On the degraded scans
      OCR inserts a blank line *between* rows -- 40 of the 100 lab
      reports have one inside RESULTS -- and a blank-line terminator
      truncated the table at the first gap (85/100 labs lost results).
      The next section heading is the only reliable terminator.
    * **A trailing footer is harmless.** With no blank-line stop, a lab
      section runs on into the page footer; none of the footer prose
      matches the result or item patterns (a result needs a numeric
      value on the line), so it is ignored line by line.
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
            continue
        if _SECTION_HEADERS.match(stripped):
            break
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
        lab.mrn = _fix_identifier(mrn_match.group("value").strip())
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
        claim.member_id = _fix_identifier(member_match.group("value").strip())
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
        claim.billed_items.append(
            ExtractedBilledItem(
                code=match.group("code").strip().upper(),
                name=match.group("name").strip(),
                amount=_parse_amount(match.group("amount")),
                box=_find_box(result, match.group("code")),
            )
        )

    if not claim.billed_items:
        claim.missing_fields.append("billed_items")

    total_match = _TOTAL.search(text)
    if total_match:
        claim.total_amount = _parse_amount(total_match.group("value"))

    return claim


def extract_claim_id(result: OcrResult) -> str | None:
    """Pull just the claim id -- used to route a document to its claim."""
    match = _CLAIM_ID.search(result.text)
    return match.group("value").strip() if match else None

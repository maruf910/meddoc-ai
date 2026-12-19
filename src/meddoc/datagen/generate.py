"""The synthetic data generator.

Produces, from a single seed, a complete and reproducible dataset:

    data/pdf/       born-digital claim forms and lab reports
    data/scans/    the same documents as degraded PNG "scans"
    data/truth/    ground-truth JSON for every claim
    data/policies/ synthetic insurance policy documents
    data/notes/    ICD-10 training notes

Reproducibility
---------------
Every random choice comes from a seeded ``numpy.random.Generator`` and a
``Faker`` instance seeded from the same root seed. Running the generator twice
with the same seed produces byte-identical output.

Anomaly injection
-----------------
Roughly 10% of claims carry a deliberately injected defect. The defect
*determines* the expected decision, so the ground truth is never hand-labelled
and can never contradict the injected error:

    patient/date mismatch, missing field   -> REVIEW
    unsupported test, coverage exclusion    -> REJECT
    critical lab value                      -> REVIEW
    none                                    -> APPROVE
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from faker import Faker

from meddoc.common.config import get_settings
from meddoc.common.logging import get_logger
from meddoc.datagen import degrade as deg
from meddoc.datagen.catalog import (
    CLASS_SIGNAL_MAX,
    CLASS_SIGNAL_MIN,
    COMORBID_PAIRS,
    CRITICAL_RULES_BY_TEST,
    DIAGNOSES,
    DIAGNOSES_BY_CODE,
    GENERIC_FRAMES,
    GENERIC_TEST_PANELS,
    ICD_DESCRIPTIONS,
    LAB_TESTS,
    LAB_TESTS_BY_NAME,
    PROVIDERS,
    SHARED_COMPLAINTS,
    SHARED_EXAMS,
    SHARED_FINDINGS,
    SHARED_HISTORIES,
    SHARED_PLANS,
    Diagnosis,
    LabTest,
    format_value,
)
from meddoc.datagen.render import render_claim_form, render_lab_report
from meddoc.datagen.schemas import (
    Anomaly,
    BilledItem,
    ClaimForm,
    DiagnosisNote,
    DocumentTruth,
    LabReport,
    LabResult,
    PolicyDocument,
)

logger = get_logger("datagen")

ROOT_SEED = 20260314

# Roughly 10% of claims get an injected defect.
ANOMALY_RATE = 0.10

# Amount range (AED) for a single billed item.
AMOUNT_MIN, AMOUNT_MAX = 40.0, 850.0

# Probability weights for each anomaly kind.
ANOMALY_WEIGHTS: dict[str, float] = {
    "patient_mismatch": 0.22,
    "date_mismatch": 0.16,
    "missing_field": 0.18,
    "unsupported_test": 0.18,
    "coverage_exclusion": 0.12,
    "critical_value": 0.14,
}


@dataclass
class GeneratorConfig:
    """Knobs for the generator. Everything is seeded from ``seed``."""

    n_claims: int = 100
    seed: int = ROOT_SEED
    n_notes: int = 2000
    scan_severity: float = 0.70
    clean_scans: bool = True
    data_dir: Path | None = None
    # How often a note carries a symptom that several diagnoses share.
    # This is the knob that controls how *hard* the ICD-10 task is.
    shared_finding_rate: float = 0.55
    # How often a note carries a second, comorbid diagnosis.
    comorbidity_rate: float = 0.30


class Generator:
    """Generates the full synthetic dataset."""

    def __init__(self, config: GeneratorConfig) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.py_rng = random.Random(config.seed)
        # en_GB is the closest available English locale for Gulf-style names.
        # ar_AE is available for the Arabic milestone (M12).
        self.faker = Faker("en_GB")
        self.faker.seed_instance(config.seed)
        self.shared_finding_rate = config.shared_finding_rate
        self.comorbidity_rate = config.comorbidity_rate

        settings = get_settings()
        self.data_dir = Path(config.data_dir or settings.data_dir)
        self.pdf_dir = self.data_dir / "pdf"
        self.scans_dir = self.data_dir / "scans"
        self.truth_dir = self.data_dir / "truth"
        self.policies_dir = self.data_dir / "policies"
        self.notes_dir = self.data_dir / "notes"

    # --- helpers ------------------------------------------------------------

    def _pick(self, options: list[Any] | tuple[Any, ...]) -> Any:
        return options[self.py_rng.randrange(len(options))]

    def _pick_comorbid(self, code: str) -> str | None:
        """A second diagnosis to mention in a note, if one pairs with it.

        Returns ``None`` when the class has no configured partner, which
        keeps the comorbidity rate honest rather than inventing an
        arbitrary second class.
        """
        partners: list[str] = []
        for a, b in COMORBID_PAIRS:
            if a == code:
                partners.append(b)
            elif b == code:
                partners.append(a)
        if not partners:
            return None
        return self._pick(partners)

    @staticmethod
    def _unlisted_tests(diagnosis: Diagnosis) -> list[str]:
        """Tests the policy neither covers nor excludes for this diagnosis.

        These are the "plausible but not scheduled" investigations: a
        real outpatient claim might include one, but the schedule for
        this diagnosis says nothing about it. That is a *different*
        situation from an explicit exclusion, and the coverage rules
        treat it differently -- review, not reject.

        Returning the real test names (not procedure codes) keeps the
        injected item looking like something a clinic would actually
        put on a claim form, so the OCR and extraction stages see the
        same kind of text they see everywhere else.
        """
        covered = set(diagnosis.typical_tests)
        excluded = set(diagnosis.excluded_tests)
        return [
            test.name
            for test in LAB_TESTS
            if test.name not in covered and test.name not in excluded
        ]

    def _member_id(self) -> str:
        return f"MEM{self.faker.random_int(min=100000, max=999999)}"

    def _mrn(self) -> str:
        return f"MRN{self.faker.random_int(min=100000, max=999999)}"

    # --- lab results --------------------------------------------------------

    def _make_result(self, test: LabTest, rng: np.random.Generator) -> LabResult:
        """Generate a realistic value: usually normal, sometimes abnormal.

        The value is deliberately kept *out* of the policy's critical
        range. A critical value is a special event that the
        ``critical_value`` anomaly injects on purpose, with the ground
        truth updated to match. If ordinary random generation could land
        in the critical range, a claim would show a critical result that
        nothing in its truth accounts for -- the ground truth would
        contradict the document, which is the one thing this project
        promises never to happen.
        """
        # 70% normal, 30% abnormal (biased upward for glucose/lipids).
        if rng.random() < 0.70:
            value = float(rng.uniform(test.low, test.high))
        else:
            spread = float(rng.uniform(0.15, 0.75))
            if rng.random() < 0.6:
                value = float(test.high + (test.high - test.low) * spread)
            else:
                value = float(test.low - (test.high - test.low) * spread)
            value = max(0.0, value)

        value = round(value, test.precision)
        value = self._push_out_of_critical_range(test, value)
        return LabResult(
            test=test.name,
            value=format_value(value, test.unit),
            unit=test.unit,
            flag=test.flag_for(value),
            reference_low=test.low,
            reference_high=test.high,
        )

    @staticmethod
    def _push_out_of_critical_range(test: LabTest, value: float) -> float:
        """Move a value back inside the non-critical band, if needed.

        We pull it back to just inside the *reference* range rather than
        just inside the critical bound, so the result reads as an
        ordinary abnormal value (flag H or L) instead of a value that
        happens to sit a hair below a critical threshold.
        """
        rule = CRITICAL_RULES_BY_TEST.get(test.name)
        if rule is None:
            return value
        if rule.above is not None and value > rule.above:
            safe = min(rule.above * 0.95, test.high)
            return round(max(safe, test.low), test.precision)
        if rule.below is not None and value < rule.below:
            safe = max(rule.below * 1.05, test.low)
            return round(min(safe, test.high), test.precision)
        return value

    def _lab_results_for(
        self, diagnosis: Diagnosis, count: int, rng: np.random.Generator
    ) -> list[LabResult]:
        """Pick tests (mostly typical for the diagnosis) and generate values."""
        typical = [
            LAB_TESTS_BY_NAME[name] for name in diagnosis.typical_tests if name in LAB_TESTS_BY_NAME
        ]
        others = [t for t in LAB_TESTS if t not in typical]

        chosen: list[LabTest] = []
        n_typical = min(len(typical), max(1, int(count * 0.6)))
        chosen.extend(self.py_rng.sample(typical, n_typical))
        remaining = count - len(chosen)
        if remaining > 0 and others:
            chosen.extend(self.py_rng.sample(others, min(remaining, len(others))))

        # Keep the order stable and deterministic.
        order = {t.name: i for i, t in enumerate(LAB_TESTS)}
        chosen.sort(key=lambda t: order.get(t.name, 999))
        return [self._make_result(test, rng) for test in chosen]

    # --- claim construction -------------------------------------------------

    def _build_claim(self, index: int) -> DocumentTruth:
        rng = np.random.default_rng(self.config.seed + index * 7919)
        claim_id = f"C-{index:04d}"
        doc_suffix = f"{index:04d}"

        diagnosis = self._pick(list(DIAGNOSES))
        patient = self.faker.name()
        provider = self._pick(list(PROVIDERS))
        claim_date = date(2026, 1, 1) + timedelta(days=self.py_rng.randint(0, 150))

        # --- lab report ---
        n_results = self.py_rng.randint(5, 11)
        results = self._lab_results_for(diagnosis, n_results, rng)
        layout = self._pick(["plain", "table", "two_column"])
        lab = LabReport(
            doc_id=f"lab_{doc_suffix}",
            patient=patient,
            mrn=self._mrn(),
            report_date=claim_date,
            layout=layout,
            provider=provider,
            results=results,
        )

        # --- billed items ---
        #
        # A legitimate claim bills only what the policy covers for this
        # diagnosis. That sounds obvious, but it is load-bearing: the
        # coverage rules distinguish three states -- "covered",
        # "excluded" and "not listed" -- and an item the policy never
        # mentions is the *unsupported* case. If we billed arbitrary
        # tests here, every normal claim would land in "not listed"
        # and the rule would fire on every one of them, drowning the
        # genuine cases.
        #
        # So: normal claims are drawn from the diagnosis's covered
        # list; "not listed" and "excluded" items appear only when an
        # anomaly deliberately injects them.
        n_items = self.py_rng.randint(2, 5)
        typical = [LAB_TESTS_BY_NAME[n] for n in diagnosis.typical_tests if n in LAB_TESTS_BY_NAME]
        picked = self.py_rng.sample(typical, min(n_items, len(typical)))
        billed = [
            BilledItem(
                code=test.code,
                name=test.name,
                amount=round(self.py_rng.uniform(AMOUNT_MIN, AMOUNT_MAX), 2),
            )
            for test in picked
        ]

        claim = ClaimForm(
            doc_id=f"claim_{doc_suffix}",
            claim_id=claim_id,
            patient=patient,
            member_id=self._member_id(),
            claim_date=claim_date,
            provider=provider,
            diagnosis_text=diagnosis.claim_text,
            icd10_code=diagnosis.code,
            billed_items=billed,
        )

        truth = DocumentTruth(
            claim_id=claim_id,
            lab_report=lab,
            claim_form=claim,
            expected_icd10=diagnosis.code,
            expected_coverage=True,
        )

        # --- anomaly injection ---
        if rng.random() < ANOMALY_RATE:
            self._inject_anomaly(truth, diagnosis, rng)

        return truth

    def _inject_anomaly(
        self, truth: DocumentTruth, diagnosis: Diagnosis, rng: np.random.Generator
    ) -> None:
        """Inject one defect and set the expected decision accordingly."""
        kinds = list(ANOMALY_WEIGHTS)
        weights = [ANOMALY_WEIGHTS[k] for k in kinds]
        kind = str(rng.choice(kinds, p=weights))

        if kind == "patient_mismatch":
            other = self.faker.name()
            truth.lab_report.patient = other
            truth.anomalies.append(
                Anomaly(
                    kind="patient_mismatch",
                    detail=f"lab report names {other}, claim names {truth.claim_form.patient}",
                )
            )
            truth.expected_decision = "REVIEW"

        elif kind == "date_mismatch":
            shifted = truth.claim_form.claim_date + timedelta(days=self.py_rng.randint(2, 20))
            truth.lab_report.report_date = shifted
            truth.anomalies.append(
                Anomaly(
                    kind="date_mismatch",
                    detail=f"lab date {shifted} != claim date {truth.claim_form.claim_date}",
                )
            )
            truth.expected_decision = "REVIEW"

        elif kind == "missing_field":
            # Drop a field from the claim form by nulling it out.
            if self.py_rng.random() < 0.5:
                truth.claim_form.diagnosis_text = ""
                field_name = "diagnosis_text"
            else:
                truth.claim_form.member_id = ""
                field_name = "member_id"
            truth.anomalies.append(
                Anomaly(kind="missing_field", detail=f"claim form is missing {field_name}")
            )
            truth.expected_decision = "REVIEW"

        elif kind == "unsupported_test":
            # A billed test the policy does not mention for this
            # diagnosis: neither covered nor explicitly excluded.
            #
            # This is deliberately *not* the same defect as
            # ``coverage_exclusion``. The policy distinguishes "you
            # may not bill this" from "this needs a clinical
            # justification you have not supplied", and the two
            # deserve different outcomes: an explicit exclusion is
            # rejected, an unlisted item goes to a reviewer. If both
            # anomalies billed from the excluded list, one of the two
            # rules would never fire and the other would fire twice.
            unlisted = self._unlisted_tests(diagnosis)
            if unlisted:
                name = unlisted[self.py_rng.randrange(len(unlisted))]
                test = LAB_TESTS_BY_NAME.get(name)
                code = test.code if test is not None else f"PROC-{name.upper().replace(' ', '-')}"
                amount = 95.0 if test is not None else 1200.0
                truth.claim_form.billed_items.append(
                    BilledItem(code=code, name=name, amount=amount)
                )
                truth.anomalies.append(
                    Anomaly(
                        kind="unsupported_test",
                        detail=f"{name} is not listed as covered for {diagnosis.code}",
                    )
                )
                truth.expected_coverage = False
                truth.expected_decision = "REVIEW"
            else:
                # Fall back to a missing field.
                truth.claim_form.diagnosis_text = ""
                truth.anomalies.append(
                    Anomaly(kind="missing_field", detail="claim form is missing diagnosis_text")
                )
                truth.expected_decision = "REVIEW"

        elif kind == "coverage_exclusion":
            excluded = diagnosis.excluded_tests
            if excluded:
                name = excluded[self.py_rng.randrange(len(excluded))]
                truth.claim_form.billed_items.append(
                    BilledItem(
                        code=f"PROC-{name.upper().replace(' ', '-')}", name=name, amount=1450.0
                    )
                )
                truth.anomalies.append(
                    Anomaly(
                        kind="coverage_exclusion",
                        detail=f"{name} excluded by policy for {diagnosis.code}",
                    )
                )
                truth.expected_coverage = False
                truth.expected_decision = "REJECT"
            else:
                truth.claim_form.diagnosis_text = ""
                truth.anomalies.append(
                    Anomaly(kind="missing_field", detail="claim form is missing diagnosis_text")
                )
                truth.expected_decision = "REVIEW"

        elif kind == "critical_value":
            rule_tests = [t for t in CRITICAL_RULES_BY_TEST if t in LAB_TESTS_BY_NAME]
            test_name = rule_tests[self.py_rng.randrange(len(rule_tests))]
            rule = CRITICAL_RULES_BY_TEST[test_name]
            test = LAB_TESTS_BY_NAME[test_name]
            # Step just past whichever bound the policy defines. Every
            # rule in the table currently has an upper bound, but a
            # below-only rule must not silently get a value of 1024 --
            # that would be a critical value on paper and a nonsense
            # number in the lab.
            if rule.above is not None:
                critical = rule.above + max(25.0, rule.above * 0.1)
            elif rule.below is not None:
                critical = max(0.0, rule.below - max(5.0, rule.below * 0.1))
            else:  # pragma: no cover -- no such rule exists today
                critical = float(test.high)
            critical = round(critical, test.precision)
            truth.lab_report.results.append(
                LabResult(
                    test=test.name,
                    value=format_value(critical, test.unit),
                    unit=test.unit,
                    flag="CRIT",
                    reference_low=test.low,
                    reference_high=test.high,
                )
            )
            truth.anomalies.append(
                Anomaly(
                    kind="critical_value",
                    detail=f"{test.name} = {critical}{test.unit} is a critical value",
                )
            )
            truth.expected_decision = "REVIEW"

    # --- ICD notes dataset --------------------------------------------------

    def _make_note(self, index: int, diagnosis: Diagnosis) -> DiagnosisNote:
        """A short, noisy clinical note for one diagnosis.

        The note describes the patient; it does **not** name the
        diagnosis. This matters more than it looks.

        The earlier version pasted the class name into the note
        ("T2DM, 11 years duration"), and 92% of notes contained a
        verbatim alias. A bag-of-words classifier then scored a
        perfect 1.0 macro-F1 -- not because TF-IDF is that good, but
        because the answer was printed on the page. The benchmark had
        nothing to measure, and the three-way comparison the project
        exists to make would have been meaningless.

        So the notes are now written the way real documentation is:
        findings and measurements, with the diagnosis as the conclusion
        to be drawn rather than a given. That makes the task hard
        enough to discriminate, and it makes the *value* of a semantic
        model visible.

        A second fix was needed on top of that one. Removing the
        aliases made the classes *separable*, but they were still
        **disjoint**: no token appeared in two classes, so one keyword
        ("polyuria", "dysuria", "wheeze") identified the diagnosis and
        TF-IDF scored a perfect 1.0. A benchmark where a keyword
        solves the task measures nothing.

        Real notes share vocabulary -- "fatigue", "fever", "nocturia",
        "chest tightness" all appear across several diagnoses -- and
        real patients often have more than one condition. So the notes
        now mix in:
        * a **shared finding**, drawn from the pool of symptoms that
          several classes present with, and
        * with some probability, a **comorbid** second diagnosis.

        Even that was not enough, and the reason is worth recording.
        The *template* still carried the whole signal: each diagnosis
        had seven templates, every one written in vocabulary unique to
        that diagnosis. A note is 12-20 tokens, so if 10 of them are
        class-unique, one shared symptom cannot unbalance the
        classifier. Adding overlap in the margins of a note does
        nothing when its centre is a keyword.

        The fix is structural. A note is now a **frame** -- shared
        across all ten classes, carrying most of the text -- with the
        class-specific evidence in one slot inside it:

            "Patient presents with {complaint} for {days} days."
            "Background of {history}. Examination: {exam}."
            "Investigations: {tests}. {signal}. Plan: {plan}."

        The complaint, history, examination, investigation panel and
        plan are drawn from pools that span every class, so the same
        words appear under many labels. Only ``{signal}`` -- one to
        three class-specific findings -- is discriminative. A model
        has to learn *which* signal matters, not memorise a template.
        """
        # The clinical values a note quotes. Each is drawn from a
        # clinically plausible range, so the note is internally
        # consistent.
        a1c = round(self.py_rng.uniform(5.5, 12.5), 1)
        bp = f"{self.py_rng.randint(120, 175)}/{self.py_rng.randint(70, 105)}"
        ldl = round(self.py_rng.uniform(1.4, 6.0), 1)
        days = self.py_rng.randint(2, 30)
        hb = round(self.py_rng.uniform(7.5, 11.8), 1)
        ferritin = self.py_rng.randint(2, 18)
        esr = self.py_rng.randint(2, 45)
        crp = self.py_rng.randint(2, 60)
        potassium = round(self.py_rng.uniform(3.2, 5.8), 1)
        temp = round(self.py_rng.uniform(37.1, 39.2), 1)
        fpg = self.py_rng.randint(110, 220)
        rbs = self.py_rng.randint(180, 340)
        pef = self.py_rng.randint(240, 450)
        culture = f"{self.py_rng.randint(10000, 90000)} CFU/mL"

        values = dict(
            short=diagnosis.short,
            year=self.py_rng.randint(1998, 2024),
            years=self.py_rng.randint(1, 20),
            days=days,
            a1c=a1c,
            bp=bp,
            ldl=ldl,
            hb=hb,
            ferritin=ferritin,
            esr=esr,
            crp=crp,
            potassium=potassium,
            temp=temp,
            fpg=fpg,
            rbs=rbs,
            pef=pef,
            culture=culture,
        )

        # The class-specific signal: one to three findings that point
        # at this diagnosis and nothing else.
        n_signals = self.py_rng.randint(CLASS_SIGNAL_MIN, CLASS_SIGNAL_MAX)
        signals: list[str] = []
        pool = list(diagnosis.findings)
        self.py_rng.shuffle(pool)
        for finding in pool[:n_signals]:
            signals.append(finding.format(**values))

        # Some notes also quote a measurement, which is a stronger
        # signal than a symptom -- "HbA1c 9.2" is nearly diagnostic,
        # "polyuria" is not.
        if self.py_rng.random() < 0.45:
            quote = self._pick(list(diagnosis.clinical_templates)).format(**values)
            signals.append(quote.rstrip(". "))

        frame_values = {
            **values,
            "complaint": self._pick(list(SHARED_COMPLAINTS)),
            "history": self._pick(list(SHARED_HISTORIES)),
            "exam": self._pick(list(SHARED_EXAMS)),
            "tests": self._pick(list(GENERIC_TEST_PANELS)),
            "plan": self._pick(list(SHARED_PLANS)),
            "signal": ". ".join(s.capitalize() for s in signals),
        }

        text = self._pick(list(GENERIC_FRAMES)).format(**frame_values)

        # Make the note genuinely *ambiguous* rather than cleanly
        # separable. Two mechanisms, both modelled on real primary
        # care:
        #
        # 1. A **shared finding** -- a symptom several classes present
        #    with ("fatigue", "fever", "nocturia"). This is the token
        #    that used to be a dead giveaway for one class.
        # 2. A **comorbid** second diagnosis, which adds that class's
        #    own findings to the note.
        #
        # The label stays the *primary* diagnosis, which is the
        # convention real coding follows: when a patient has
        # hypertension and type 2 diabetes, the claim is coded for the
        # condition the encounter was about.
        if self.py_rng.random() < self.shared_finding_rate:
            shared = [
                finding
                for finding, codes in SHARED_FINDINGS
                if diagnosis.code in codes
            ]
            if shared:
                text = f"{text} {self._pick(shared).capitalize()}."

        if self.py_rng.random() < self.comorbidity_rate:
            comorbid_code = self._pick_comorbid(diagnosis.code)
            if comorbid_code is not None:
                comorbid = DIAGNOSES_BY_CODE[comorbid_code]
                extra = self._pick(list(comorbid.findings))
                text = f"{text} Also {extra.format(**values).rstrip('. ')}."

        if self.py_rng.random() < 0.35:
            noise = self._pick(
                [
                    "Per protocol.",
                    "Patient advised to continue medication.",
                    "Follow up in clinic.",
                    "Records reviewed.",
                    "Discussed with specialist.",
                    "Consent obtained.",
                ]
            )
            text = f"{text} {noise}"

        if self.py_rng.random() < 0.15 and len(text) > 12:
            # Introduce a typo -- but never inside a word that carries
            # the class signal. A typo in "polyuria" is realistic
            # noise; a typo in "polyuria" *and* "dysuria" in the same
            # note is the difference between a hard task and an
            # unfair one.
            signal_words = {
                word
                for signal in signals
                for word in signal.lower().split()
                if len(word) > 4
            }
            for _ in range(12):
                pos = self.py_rng.randint(4, len(text) - 2)
                # Find the word this position falls inside.
                start = text.rfind(" ", 0, pos) + 1
                end = text.find(" ", pos)
                if end == -1:
                    end = len(text)
                if text[start:end].lower() in signal_words:
                    continue
                text = text[:pos] + text[pos + 1 :]
                break

        return DiagnosisNote(
            note_id=f"N-{index:05d}",
            text=text.strip(),
            icd10_code=diagnosis.code,
            icd10_label=ICD_DESCRIPTIONS[diagnosis.code],
        )

    def generate_notes(self, count: int) -> list[DiagnosisNote]:
        """Balanced across the 10 classes so macro-F1 is meaningful."""
        notes: list[DiagnosisNote] = []
        per_class = count // len(DIAGNOSES)
        remainder = count % len(DIAGNOSES)
        index = 0
        for i, diagnosis in enumerate(DIAGNOSES):
            n = per_class + (1 if i < remainder else 0)
            for _ in range(n):
                notes.append(self._make_note(index, diagnosis))
                index += 1
        self.py_rng.shuffle(notes)
        return notes

    # --- policy documents ----------------------------------------------------

    def generate_policies(self) -> list[PolicyDocument]:
        """Synthetic policy docs: what is covered, what is excluded, limits."""
        docs: list[PolicyDocument] = []
        index = 1
        for diagnosis in DIAGNOSES:
            covered = ", ".join(diagnosis.typical_tests)
            excluded = ", ".join(diagnosis.excluded_tests)
            docs.append(
                PolicyDocument(
                    doc_id=f"policy_{index:02d}",
                    title=f"Outpatient Coverage Schedule - {diagnosis.label}",
                    section="Section 2: Covered Investigations",
                    body=(
                        f"For members diagnosed with {diagnosis.label} (ICD-10 {diagnosis.code}), "
                        f"the following outpatient investigations are covered without prior authorisation: "
                        f"{covered}. Routine repeat testing is covered once per calendar year unless "
                        f"medically indicated. Pre-authorisation is not required for these items."
                    ),
                )
            )
            docs.append(
                PolicyDocument(
                    doc_id=f"policy_{index:02d}",
                    title=f"Outpatient Coverage Schedule - {diagnosis.label}",
                    section="Section 3: Exclusions and Non-Covered Items",
                    body=(
                        f"The following items are not covered for members with {diagnosis.label} "
                        f"(ICD-10 {diagnosis.code}) and are payable only by the member: "
                        f"{excluded}. Claims submitted for excluded items are rejected. "
                        f"Diagnostic imaging must be supported by a documented clinical indication."
                    ),
                )
            )
            index += 1

        # General policy sections.
        docs.append(
            PolicyDocument(
                doc_id="policy_general",
                title="Sahala Health Insurance - Outpatient Claims Policy",
                section="Section 1: General Requirements",
                body=(
                    "All outpatient claims must state the member identifier, the treating provider, "
                    "the date of service and a primary diagnosis. A claim form and the corresponding "
                    "laboratory report must refer to the same member and the same date of service. "
                    "Claims that fail these checks are referred for manual review."
                ),
            )
        )
        docs.append(
            PolicyDocument(
                doc_id="policy_general",
                title="Sahala Health Insurance - Outpatient Claims Policy",
                section="Section 4: Critical Values",
                body=(
                    "A laboratory result that falls within the published critical value range must be "
                    "communicated to the treating clinician within one hour and the member must be "
                    "contacted. Such claims are held for medical review before processing and are never "
                    "auto-approved or auto-rejected."
                ),
            )
        )
        docs.append(
            PolicyDocument(
                doc_id="policy_general",
                title="Sahala Health Insurance - Outpatient Claims Policy",
                section="Section 5: Duplicate and Unsupported Claims",
                body=(
                    "A billed investigation that is not clinically supported by the stated diagnosis is "
                    "not payable. Where the billed investigation is listed as excluded for the diagnosis "
                    "on the member's coverage schedule, the claim is rejected. Where support is unclear "
                    "from the documentation submitted, the claim is routed to a medical reviewer."
                ),
            )
        )
        docs.append(
            PolicyDocument(
                doc_id="policy_general",
                title="Sahala Health Insurance - Outpatient Claims Policy",
                section="Section 6: Coding Standards",
                body=(
                    "Diagnoses must be coded to ICD-10 using the member's clinical documentation. "
                    "The code used for adjudication must be the code whose description best matches the "
                    "documented diagnosis text. Where the documentation is insufficient to determine a code, "
                    "the claim is referred for medical review."
                ),
            )
        )
        return docs

    # --- file output ---------------------------------------------------------

    def _pdf_to_png(self, pdf_path: Path, out_png: Path, dpi: int = 150) -> None:
        """Rasterize a PDF page to PNG using poppler (pdftoppm).

        150 DPI is what a typical office scanner produces. Higher DPI makes
        every OCR engine look perfect, which destroys the benchmark's ability
        to discriminate between them.
        """
        from pdf2image import convert_from_path

        images = convert_from_path(str(pdf_path), dpi=dpi)
        if not images:
            raise RuntimeError(f"no page rendered from {pdf_path}")
        out_png.parent.mkdir(parents=True, exist_ok=True)
        images[0].save(out_png)

    def _write_json(self, path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    # --- main ----------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        """Generate everything. Returns a summary dict."""
        self._prepare_dirs()

        logger.info(
            "generating synthetic dataset",
            extra={"stage": "datagen", "n_claims": self.config.n_claims, "seed": self.config.seed},
        )

        # --- claims ---
        truths: list[DocumentTruth] = []
        for index in range(self.config.n_claims):
            truth = self._build_claim(index)
            truths.append(truth)

            lab_pdf = self.pdf_dir / f"{truth.lab_report.doc_id}.pdf"
            claim_pdf = self.pdf_dir / f"{truth.claim_form.doc_id}.pdf"
            lab_rendered = render_lab_report(truth.lab_report, lab_pdf)
            claim_rendered = render_claim_form(truth.claim_form, claim_pdf)

            # Ground truth JSON. `ideal_text` is what a perfect OCR pass should
            # read back -- M2 computes CER against exactly this.
            self._write_json(
                self.truth_dir / f"{truth.claim_id}.json",
                {
                    **truth.model_dump(mode="json"),
                    "ideal_text": {
                        "lab_report": lab_rendered.text,
                        "claim_form": claim_rendered.text,
                    },
                    "scan_files": {
                        "lab_report": f"{truth.lab_report.doc_id}.png",
                        "claim_form": f"{truth.claim_form.doc_id}.png",
                    },
                    "pdf_files": {
                        "lab_report": f"{truth.lab_report.doc_id}.pdf",
                        "claim_form": f"{truth.claim_form.doc_id}.pdf",
                    },
                },
            )

        # --- policies ---
        policies = self.generate_policies()
        for policy in policies:
            self._write_json(
                self.policies_dir / f"{policy.doc_id}_{_slug(policy.section)}.json",
                policy.model_dump(mode="json"),
            )
        # Also write a single combined corpus file for the RAG module.
        corpus = [
            {"doc_id": p.doc_id, "section": p.section, "title": p.title, "text": p.body}
            for p in policies
        ]
        (self.policies_dir / "corpus.json").write_text(
            json.dumps(corpus, indent=2), encoding="utf-8"
        )

        # --- ICD notes ---
        notes = self.generate_notes(self.config.n_notes)
        self._write_json(
            self.notes_dir / "notes.json",
            [n.model_dump(mode="json") for n in notes],
        )

        # --- scans (rasterize + degrade) ---
        scan_count = 0
        severity_rng = np.random.default_rng(self.config.seed + 1)
        for truth in truths:
            for doc_id in (truth.lab_report.doc_id, truth.claim_form.doc_id):
                pdf_path = self.pdf_dir / f"{doc_id}.pdf"
                clean_png = self.scans_dir / f"{doc_id}_clean.png"
                scan_png = self.scans_dir / f"{doc_id}.png"
                self._pdf_to_png(pdf_path, clean_png)
                profile = deg.random_profile(severity_rng, self.config.scan_severity)
                deg.degrade_file(clean_png, scan_png, profile, severity_rng)
                scan_count += 1

        summary = self._summarise(truths, policies, notes, scan_count)
        self._write_json(self.data_dir / "dataset_summary.json", summary)
        logger.info("dataset generated", extra={"stage": "datagen", **summary})
        return summary

    def _prepare_dirs(self) -> None:
        for path in (
            self.pdf_dir,
            self.scans_dir,
            self.truth_dir,
            self.policies_dir,
            self.notes_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def _summarise(
        self,
        truths: list[DocumentTruth],
        policies: list[PolicyDocument],
        notes: list[DiagnosisNote],
        scan_count: int,
    ) -> dict[str, Any]:
        decisions: dict[str, int] = {}
        anomalies: dict[str, int] = {}
        layouts: dict[str, int] = {}
        for truth in truths:
            decisions[truth.expected_decision] = decisions.get(truth.expected_decision, 0) + 1
            layouts[truth.lab_report.layout] = layouts.get(truth.lab_report.layout, 0) + 1
            for anomaly in truth.anomalies:
                anomalies[anomaly.kind] = anomalies.get(anomaly.kind, 0) + 1
        return {
            "seed": self.config.seed,
            "n_claims": len(truths),
            "n_scans": scan_count,
            "n_policy_docs": len(policies),
            "n_notes": len(notes),
            "expected_decisions": decisions,
            "anomaly_counts": anomalies,
            "lab_layouts": layouts,
            "scan_severity": self.config.scan_severity,
        }


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text).strip("_").lower()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the MedDoc AI synthetic dataset.")
    parser.add_argument(
        "-n", "--n-claims", type=int, default=100, help="number of claims to generate"
    )
    parser.add_argument("--seed", type=int, default=ROOT_SEED, help="random seed")
    parser.add_argument("--notes", type=int, default=2000, help="number of ICD-10 training notes")
    parser.add_argument(
        "--severity",
        type=float,
        default=0.70,
        help="scan degradation severity in [0, 1]",
    )
    parser.add_argument("--out", type=Path, default=None, help="output data directory")
    args = parser.parse_args(argv)

    config = GeneratorConfig(
        n_claims=args.n_claims,
        seed=args.seed,
        n_notes=args.notes,
        scan_severity=args.severity,
        data_dir=args.out,
    )
    summary = Generator(config).run()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

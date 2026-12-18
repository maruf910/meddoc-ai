"""Clinical catalog: diagnoses, tests, reference ranges, and coverage rules.

This is the domain vocabulary of the whole project. Keeping it in one place
means the generator, the ICD-10 classifier, the policy RAG, and the decision
engine all agree on what "HbA1c" is, what its normal range is, and which
diagnoses it is covered for.

All clinical content here is **synthetic reference material** for a fictional
insurer. It is not clinical guidance and not derived from real patient data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# --- ICD-10 target classes (M5) --------------------------------------------


@dataclass(frozen=True)
class Diagnosis:
    """A target ICD-10 class and everything needed to generate its content."""

    code: str
    label: str
    short: str
    # Abbreviations and synonyms a doctor would actually write.
    aliases: tuple[str, ...]
    # Common phrasings for "known case of X".
    note_templates: tuple[str, ...]
    # Lab tests that are typically ordered for this diagnosis.
    typical_tests: tuple[str, ...]
    # Tests that are NOT covered for this diagnosis under the policy.
    excluded_tests: tuple[str, ...]
    # Diagnosis text shown on the claim form.
    claim_text: str


DIAGNOSES: tuple[Diagnosis, ...] = (
    Diagnosis(
        code="E11",
        label="Type 2 diabetes mellitus",
        short="T2DM",
        aliases=("T2DM", "DM2", "Type 2 DM", "NIDDM"),
        note_templates=(
            "Known case of {short} since {year}.",
            "{short}, {years} years duration, on oral hypoglycemics.",
            "Established {short} with poor glycemic control.",
            "Patient with {short}, last HbA1c {a1c}.",
            "Type 2 diabetes mellitus, known case of {short}.",
        ),
        typical_tests=("HbA1c", "Fasting Glucose", "Lipid Profile", "Serum Creatinine"),
        excluded_tests=("MRI Brain", "CT Chest", "Echocardiography"),
        claim_text="T2DM, known case",
    ),
    Diagnosis(
        code="I10",
        label="Essential (primary) hypertension",
        short="HTN",
        aliases=("HTN", "Essential HTN", "High BP", "Hypertension"),
        note_templates=(
            "Known case of {short} for {years} years.",
            "{short}, controlled on antihypertensives.",
            "Essential hypertension, stable.",
            "Chronic {short} with good medication adherence.",
            "Known case of {short}, last BP {bp}.",
        ),
        typical_tests=(
            "Complete Blood Count",
            "Serum Creatinine",
            "Lipid Profile",
            "Serum Potassium",
        ),
        excluded_tests=("MRI Brain", "CT Abdomen", "HbA1c"),
        claim_text="Essential hypertension",
    ),
    Diagnosis(
        code="J20",
        label="Acute bronchitis",
        short="Bronchitis",
        aliases=("Acute Bronchitis", "Chest Infection", "Cough", "URTI"),
        note_templates=(
            "Acute {short}, {days} days duration.",
            "Presented with productive cough, likely {short}.",
            "Known case of {short}.",
            "Chest infection ({short}) with fever.",
            "Acute bronchitis with wheeze.",
        ),
        typical_tests=("Complete Blood Count", "Chest X-Ray", "C-Reactive Protein"),
        excluded_tests=("HbA1c", "Lipid Profile", "MRI Brain", "CT Chest"),
        claim_text="Acute bronchitis",
    ),
    Diagnosis(
        code="D50",
        label="Iron deficiency anaemia",
        short="Iron Deficiency Anaemia",
        aliases=("Iron Deficiency Anemia", "IDA", "Microcytic Anemia", "Low Hb"),
        note_templates=(
            "Known case of {short}.",
            "{short}, secondary to menorrhagia.",
            "Iron deficiency anaemia, on oral iron.",
            "Microcytic anaemia for investigation.",
            "Known case of {short}, low ferritin.",
        ),
        typical_tests=("Complete Blood Count", "Serum Ferritin", "Serum Iron", "TIBC"),
        excluded_tests=("HbA1c", "MRI Brain", "Echocardiography"),
        claim_text="Iron deficiency anaemia",
    ),
    Diagnosis(
        code="J45",
        label="Asthma",
        short="Asthma",
        aliases=("Asthma", "Bronchial Asthma", "Reactive Airway Disease"),
        note_templates=(
            "Known case of {short}, uses inhalers PRN.",
            "{short}, {years} years, recurrent wheeze.",
            "Asthma exacerbation.",
            "Known case of {short}, frequent SABA use.",
            "Chronic asthma with poor control.",
        ),
        typical_tests=("Complete Blood Count", "Pulmonary Function Test", "Chest X-Ray"),
        excluded_tests=("HbA1c", "MRI Brain", "Serum Creatinine"),
        claim_text="Bronchial asthma",
    ),
    Diagnosis(
        code="N39",
        label="Urinary tract infection",
        short="UTI",
        aliases=("UTI", "Urinary Tract Infection", "Cystitis"),
        note_templates=(
            "Acute {short}, {days} days of dysuria.",
            "Known case of {short}, recurrent.",
            "Lower urinary tract infection.",
            "UTI with frequency and urgency.",
            "Acute cystitis.",
        ),
        typical_tests=("Urinalysis", "Urine Culture", "Complete Blood Count"),
        excluded_tests=("HbA1c", "MRI Brain", "Lipid Profile", "Echocardiography"),
        claim_text="Urinary tract infection",
    ),
    Diagnosis(
        code="K29",
        label="Gastritis",
        short="Gastritis",
        aliases=("Gastritis", "Chronic Gastritis", "GERD", "Acid Reflux"),
        note_templates=(
            "Known case of {short}, on PPI.",
            "{short} with epigastric pain.",
            "Chronic gastritis, H pylori positive.",
            "Gastritis, on antacid therapy.",
            "Known case of {short}.",
        ),
        typical_tests=("Complete Blood Count", "H. Pylori Stool Antigen", "Liver Function Test"),
        excluded_tests=("HbA1c", "MRI Brain", "Serum Ferritin", "Echocardiography"),
        claim_text="Chronic gastritis",
    ),
    Diagnosis(
        code="M54",
        label="Low back pain",
        short="Low Back Pain",
        aliases=("LBP", "Low Back Pain", "Lumbar Strain", "Lumbago"),
        note_templates=(
            "{short}, {days} days, no red flags.",
            "Mechanical {short}.",
            "Known case of {short}, heavy lifting injury.",
            "Acute lumbar strain.",
            "Chronic non-specific low back pain.",
        ),
        typical_tests=("Complete Blood Count", "Serum Creatinine", "ESR"),
        excluded_tests=("HbA1c", "Lipid Profile", "Urinalysis"),
        claim_text="Low back pain",
    ),
    Diagnosis(
        code="E78",
        label="Disorders of lipoprotein metabolism",
        short="Dyslipidaemia",
        aliases=("Dyslipidemia", "Hyperlipidemia", "High Cholesterol", "Dyslipidaemia"),
        note_templates=(
            "Known case of {short}.",
            "{short}, on statin therapy.",
            "Hyperlipidaemia, LDL {ldl} mmol/L.",
            "Dyslipidemia, family history of CAD.",
            "Known case of {short}, poor diet.",
        ),
        typical_tests=("Lipid Profile", "Liver Function Test", "Complete Blood Count"),
        excluded_tests=("MRI Brain", "CT Chest", "Chest X-Ray"),
        claim_text="Dyslipidaemia",
    ),
    Diagnosis(
        code="F41",
        label="Anxiety disorders",
        short="Anxiety",
        aliases=("Anxiety", "Anxiety Disorder", "GAD", "Generalized Anxiety"),
        note_templates=(
            "Known case of {short}, on medication.",
            "{short} symptoms, poor sleep.",
            "Generalised anxiety disorder.",
            "Anxiety, {years} years duration.",
            "Known case of {short}, panic attacks.",
        ),
        typical_tests=("Complete Blood Count", "Serum Creatinine", "TSH"),
        excluded_tests=("MRI Brain", "CT Chest", "Echocardiography", "HbA1c"),
        claim_text="Anxiety disorder",
    ),
)

DIAGNOSES_BY_CODE: dict[str, Diagnosis] = {d.code: d for d in DIAGNOSES}


# --- Lab test catalog -------------------------------------------------------


def format_value(value: float, unit: str) -> str:
    """Format a lab value the way a lab sheet prints it.

    This is the single source of truth for how a value looks on the page.
    Both the generator (which writes the ground truth) and the renderer
    (which draws the page) call it, so the truth can never disagree with
    the document -- which is the whole point of a synthetic dataset.

    * A test with **no unit** is qualitative: ``0`` means "Negative".
    * A whole number prints without a decimal: ``83``, not ``83.0``.
    * Otherwise we keep the significant digits: ``13.4``.
    """
    if unit == "":
        return "Negative" if value == 0 else str(value)
    if float(value).is_integer():
        return f"{int(value)}"
    return f"{value:g}"


@dataclass(frozen=True)
class LabTest:
    """A lab test with its unit, normal range, and how to generate a value."""

    name: str
    code: str
    unit: str
    low: float
    high: float
    # Decimal places used when formatting the value.
    precision: int = 1
    # Abbreviated labels seen on real lab sheets.
    aliases: tuple[str, ...] = field(default_factory=tuple)

    def flag_for(self, value: float) -> str:
        """Return the H/L/N flag for a value, with critical-range detection.

        The critical range is *not* a blanket multiplier. It is looked
        up from the policy's critical-value table (:data:`CRITICAL_RULES`),
        because "critical" is a clinical judgement, not a statistical
        one:

        * A blanket ``< low * 0.5`` rule stamped CRIT on a serum
          creatinine of 0.15 mg/dL -- which is a perfectly ordinary
          low-normal value -- because creatinine has no lower critical
          limit. Low creatinine is not an emergency; it just means the
          patient is small.
        * A blanket ``> high * 2`` rule stamped CRIT on a ferritin of
          600 ng/mL, which is odd but not a same-hour emergency.

        A test with **no** policy rule never gets a CRIT flag; it gets
        H or L, which is what a real lab sheet prints.

        So the sheet's flag and the insurer's critical list are
        consistent by construction, and the validation layer does not
        have to guess which meaning of "critical" applies.
        """
        rule = CRITICAL_RULES_BY_TEST.get(self.name)
        if rule is not None:
            if rule.above is not None and value > rule.above:
                return "CRIT"
            if rule.below is not None and value < rule.below:
                return "CRIT"
        if value > self.high:
            return "H"
        if value < self.low:
            return "L"
        return "N"


LAB_TESTS: tuple[LabTest, ...] = (
    LabTest("HbA1c", "LAB-HBA1C", "%", 4.0, 5.6, 1, ("Hb A1c", "Glycated Haemoglobin", "HBA1C")),
    LabTest("Fasting Glucose", "LAB-FPG", "mg/dL", 70.0, 99.0, 0, ("Glucose Fasting", "FBS")),
    LabTest("Random Glucose", "LAB-RPG", "mg/dL", 70.0, 140.0, 0, ("Glucose Random", "RBS")),
    LabTest(
        "Complete Blood Count",
        "LAB-CBC",
        "g/dL",
        12.0,
        16.0,
        1,
        ("CBC", "Haemoglobin", "Hemoglobin", "Hb"),
    ),
    LabTest("Lipid Profile", "LAB-LIPID", "mmol/L", 0.0, 5.2, 2, ("Lipids", "Lipid Panel", "LDL")),
    LabTest("Serum Creatinine", "LAB-SCR", "mg/dL", 0.6, 1.2, 2, ("Creatinine", "Cr")),
    LabTest("Serum Urea", "LAB-UREA", "mg/dL", 7.0, 20.0, 1, ("Urea", "BUN")),
    LabTest("Serum Potassium", "LAB-K", "mmol/L", 3.5, 5.1, 1, ("Potassium", "K+")),
    LabTest("Serum Sodium", "LAB-NA", "mmol/L", 135.0, 145.0, 1, ("Sodium", "Na+")),
    LabTest("TSH", "LAB-TSH", "mIU/L", 0.4, 4.2, 2, ("Thyroid Stimulating Hormone", "TSH Level")),
    LabTest("C-Reactive Protein", "LAB-CRP", "mg/L", 0.0, 5.0, 1, ("CRP", "C Reactive Protein")),
    LabTest(
        "ESR", "LAB-ESR", "mm/hr", 0.0, 20.0, 0, ("Erythrocyte Sedimentation Rate", "Sed Rate")
    ),
    LabTest("Serum Ferritin", "LAB-FERR", "ng/mL", 20.0, 250.0, 1, ("Ferritin", "Iron Stores")),
    LabTest("Serum Iron", "LAB-FE", "ug/dL", 60.0, 170.0, 0, ("Iron", "Fe")),
    LabTest("TIBC", "LAB-TIBC", "ug/dL", 250.0, 450.0, 0, ("Total Iron Binding Capacity",)),
    LabTest(
        "Liver Function Test", "LAB-LFT", "U/L", 7.0, 56.0, 1, ("LFT", "Liver Enzymes", "SGPT")
    ),
    LabTest(
        "H. Pylori Stool Antigen",
        "LAB-HPY",
        "",
        0.0,
        0.0,
        0,
        ("H Pylori Stool Antigen", "H. Pylori Antigen", "H Pylori", "Helicobacter Pylori"),
    ),
    LabTest("Urinalysis", "LAB-UA", "", 0.0, 0.0, 0, ("Urine Routine", "Urine R/E", "UA")),
    LabTest(
        "Urine Culture", "LAB-UCU", "CFU/mL", 0.0, 100000.0, 0, ("Urine Culture", "Urine MC/S")
    ),
    LabTest("Chest X-Ray", "LAB-CXR", "", 0.0, 0.0, 0, ("CXR", "Chest Radiograph", "X-Ray Chest")),
    LabTest(
        "Pulmonary Function Test", "LAB-PFT", "%", 80.0, 100.0, 0, ("Spirometry", "PFT", "FEV1")
    ),
    LabTest("Vitamin D", "LAB-VITD", "ng/mL", 30.0, 100.0, 1, ("25-OH Vitamin D", "Vit D3")),
    LabTest("Vitamin B12", "LAB-B12", "pg/mL", 200.0, 900.0, 0, ("B12", "Cobalamin")),
)

LAB_TESTS_BY_NAME: dict[str, LabTest] = {t.name: t for t in LAB_TESTS}

# Tests that are pure imaging / non-numeric but still appear on lab sheets.
NON_NUMERIC_TESTS = {"Urinalysis", "Urine Culture", "Chest X-Ray"}


# --- Critical value rules (FR8) ---------------------------------------------


@dataclass(frozen=True)
class CriticalRule:
    """A rule that forces a document into human review."""

    test: str
    unit: str
    below: float | None = None
    above: float | None = None
    reason: str = ""


CRITICAL_RULES: tuple[CriticalRule, ...] = (
    CriticalRule("Fasting Glucose", "mg/dL", below=40.0, above=400.0, reason="critical glucose"),
    CriticalRule("Random Glucose", "mg/dL", below=40.0, above=400.0, reason="critical glucose"),
    CriticalRule("Serum Potassium", "mmol/L", below=2.8, above=6.2, reason="critical potassium"),
    CriticalRule("Serum Sodium", "mmol/L", below=125.0, above=155.0, reason="critical sodium"),
    CriticalRule("Serum Creatinine", "mg/dL", above=5.0, reason="critical creatinine"),
    CriticalRule("HbA1c", "%", above=14.0, reason="critical HbA1c"),
)

CRITICAL_RULES_BY_TEST: dict[str, CriticalRule] = {r.test: r for r in CRITICAL_RULES}


# --- Providers ---------------------------------------------------------------

PROVIDERS: tuple[str, ...] = (
    "Al Noor Medical Center",
    "Sunrise Family Clinic",
    "Emirates Health Centre",
    "Crescent Specialist Hospital",
    "Delta Primary Care",
    "Marina Medical Centre",
    "Green Valley Clinic",
    "Horizon Diagnostics Lab",
)

# --- ICD-10 code table (full descriptions for the ICD module) ----------------

ICD_DESCRIPTIONS: dict[str, str] = {
    "E11": "Type 2 diabetes mellitus",
    "I10": "Essential (primary) hypertension",
    "J20": "Acute bronchitis",
    "D50": "Iron deficiency anaemia",
    "J45": "Asthma",
    "N39": "Urinary tract infection",
    "K29": "Gastritis",
    "M54": "Low back pain",
    "E78": "Disorders of lipoprotein metabolism and other lipoproteinaemias",
    "F41": "Anxiety disorders",
}

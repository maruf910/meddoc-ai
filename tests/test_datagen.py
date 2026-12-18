"""Tests for the synthetic data generator.

The important properties are: reproducible, correctly-labeled ground truth,
and defects that always match the expected decision.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from meddoc.datagen import degrade as deg
from meddoc.datagen.catalog import (
    CRITICAL_RULES,
    DIAGNOSES,
    LAB_TESTS,
    LAB_TESTS_BY_NAME,
)
from meddoc.datagen.generate import Generator, GeneratorConfig
from meddoc.datagen.schemas import DocumentTruth


@pytest.fixture(scope="module")
def small_dataset(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    """Generate a small dataset once for the whole module."""
    out = tmp_path_factory.mktemp("datagen")
    config = GeneratorConfig(n_claims=12, seed=42, n_notes=40, scan_severity=0.6, data_dir=out)
    summary = Generator(config).run()
    return out, summary


# --- reproducibility ---------------------------------------------------------


def test_same_seed_produces_identical_output(tmp_path: Path) -> None:
    """Two runs with the same seed must agree on every generated field."""

    def _run(name: str) -> list[dict]:
        out = tmp_path / name
        Generator(GeneratorConfig(n_claims=6, seed=7, n_notes=20, data_dir=out)).run()
        files = sorted((out / "truth").glob("*.json"))
        return [json.loads(f.read_text()) for f in files]

    assert _run("a") == _run("b")


def test_different_seeds_produce_different_output(tmp_path: Path) -> None:
    def _run(name: str, seed: int) -> list[dict]:
        out = tmp_path / name
        Generator(GeneratorConfig(n_claims=6, seed=seed, n_notes=20, data_dir=out)).run()
        return [json.loads(f.read_text()) for f in sorted((out / "truth").glob("*.json"))]

    assert _run("a", 1) != _run("b", 2)


# --- artifacts ---------------------------------------------------------------


def test_all_artifacts_are_written(small_dataset: tuple[Path, dict]) -> None:
    root, summary = small_dataset
    assert summary["n_claims"] == 12
    assert len(list((root / "pdf").glob("*.pdf"))) == 24  # 12 labs + 12 claims
    assert len(list((root / "scans").glob("*.png"))) == 48  # degraded + clean
    assert len(list((root / "truth").glob("*.json"))) == 12
    assert (root / "policies" / "corpus.json").exists()
    assert (root / "notes" / "notes.json").exists()


def test_scans_are_readable_images(small_dataset: tuple[Path, dict]) -> None:
    root, _ = small_dataset
    scan = sorted((root / "scans").glob("lab_*.png"))[0]
    with Image.open(scan) as image:
        assert image.width > 500 and image.height > 700


def test_truth_json_has_every_field_and_ideal_text(small_dataset: tuple[Path, dict]) -> None:
    root, _ = small_dataset
    truth = json.loads(sorted((root / "truth").glob("*.json"))[0].read_text())
    assert truth["claim_id"].startswith("C-")
    assert truth["lab_report"]["patient"]
    assert truth["lab_report"]["mrn"].startswith("MRN")
    assert 5 <= len(truth["lab_report"]["results"]) <= 11
    assert truth["claim_form"]["billed_items"]
    assert truth["ideal_text"]["lab_report"]
    assert truth["ideal_text"]["claim_form"]


# --- ground-truth consistency ------------------------------------------------


def test_expected_decision_matches_injected_anomaly(small_dataset: tuple[Path, dict]) -> None:
    """A REJECT must have an exclusion; an APPROVE must have no anomaly."""
    root, _ = small_dataset
    for path in sorted((root / "truth").glob("*.json")):
        truth = DocumentTruth.model_validate(json.loads(path.read_text()))
        kinds = {a.kind for a in truth.anomalies}
        if truth.expected_decision == "REJECT":
            assert kinds & {"unsupported_test", "coverage_exclusion"}, path.name
            assert truth.expected_coverage is False
        elif truth.expected_decision == "APPROVE":
            assert not kinds, f"{path.name} is APPROVE but has anomalies {kinds}"
        else:  # REVIEW
            assert kinds, path.name
            assert truth.expected_decision == "REVIEW"


def test_patient_mismatch_actually_differs(small_dataset: tuple[Path, dict]) -> None:
    root, _ = small_dataset
    for path in sorted((root / "truth").glob("*.json")):
        truth = json.loads(path.read_text())
        if any(a["kind"] == "patient_mismatch" for a in truth["anomalies"]):
            assert truth["lab_report"]["patient"] != truth["claim_form"]["patient"]
            assert truth["expected_decision"] == "REVIEW"


def test_critical_value_anomaly_sets_crit_flag(small_dataset: tuple[Path, dict]) -> None:
    root, _ = small_dataset
    critical_tests = {r.test for r in CRITICAL_RULES}
    for path in sorted((root / "truth").glob("*.json")):
        truth = json.loads(path.read_text())
        for anomaly in truth["anomalies"]:
            if anomaly["kind"] == "critical_value":
                flags = [r["flag"] for r in truth["lab_report"]["results"]]
                assert "CRIT" in flags
                assert any(r["test"] in critical_tests for r in truth["lab_report"]["results"])


def test_missing_field_anomaly_empties_a_field(small_dataset: tuple[Path, dict]) -> None:
    root, _ = small_dataset
    for path in sorted((root / "truth").glob("*.json")):
        truth = json.loads(path.read_text())
        for anomaly in truth["anomalies"]:
            if anomaly["kind"] == "missing_field":
                claim = truth["claim_form"]
                assert not claim["diagnosis_text"] or not claim["member_id"]


def test_lab_results_use_known_tests_and_valid_flags(small_dataset: tuple[Path, dict]) -> None:
    root, _ = small_dataset
    valid_flags = {"H", "L", "N", "HH", "LL", "CRIT"}
    for path in sorted((root / "truth").glob("*.json")):
        truth = json.loads(path.read_text())
        for result in truth["lab_report"]["results"]:
            assert result["test"] in LAB_TESTS_BY_NAME
            assert result["flag"] in valid_flags
            # The value is the *display string* (what the page shows),
            # so it is a str. A qualitative test shows "Negative".
            assert isinstance(result["value"], str)
            assert result["value"]


def test_flags_are_consistent_with_reference_ranges(small_dataset: tuple[Path, dict]) -> None:
    root, _ = small_dataset
    for path in sorted((root / "truth").glob("*.json")):
        truth = json.loads(path.read_text())
        for result in truth["lab_report"]["results"]:
            test = LAB_TESTS_BY_NAME[result["test"]]
            if test.high > test.low and result["flag"] in {"N", "H", "L"}:
                # Qualitative tests have no number, so there is no range to
                # check -- their value is a word like "Negative".
                try:
                    value = float(result["value"])
                except ValueError:
                    continue
                if result["flag"] == "H":
                    assert value > test.high
                elif result["flag"] == "L":
                    assert value < test.low
                else:
                    assert test.low <= value <= test.high


# --- ICD notes ---------------------------------------------------------------


def test_notes_are_balanced_across_classes(small_dataset: tuple[Path, dict]) -> None:
    root, _ = small_dataset
    notes = json.loads((root / "notes" / "notes.json").read_text())
    counts: dict[str, int] = {}
    for note in notes:
        counts[note["icd10_code"]] = counts.get(note["icd10_code"], 0) + 1
    assert len(counts) == len(DIAGNOSES)
    assert max(counts.values()) - min(counts.values()) <= 1


def test_notes_have_varied_text(small_dataset: tuple[Path, dict]) -> None:
    root, _ = small_dataset
    notes = json.loads((root / "notes" / "notes.json").read_text())
    texts = {n["text"] for n in notes}
    assert len(texts) > len(notes) * 0.9  # templates repeat, noise should differ


# --- policies ----------------------------------------------------------------


def test_policy_corpus_covers_every_diagnosis(small_dataset: tuple[Path, dict]) -> None:
    root, _ = small_dataset
    corpus = json.loads((root / "policies" / "corpus.json").read_text())
    body = " ".join(c["text"] for c in corpus)
    for diagnosis in DIAGNOSES:
        assert diagnosis.code in body
        assert diagnosis.label in body


def test_policy_corpus_states_exclusions(small_dataset: tuple[Path, dict]) -> None:
    root, _ = small_dataset
    corpus = json.loads((root / "policies" / "corpus.json").read_text())
    exclusion_sections = [c for c in corpus if "Exclusions" in c["section"]]
    assert len(exclusion_sections) == len(DIAGNOSES)


# --- degradation -------------------------------------------------------------


def test_clean_profile_is_near_identity() -> None:
    image = Image.new("RGB", (200, 200), (255, 255, 255))
    out = np.array(deg.degrade(image, deg.profile_clean))
    assert out.mean() > 250


def test_degradation_reduces_contrast_and_adds_noise() -> None:
    rng = np.random.default_rng(0)
    image = Image.new("RGB", (300, 300), (255, 255, 255))
    out = np.array(deg.degrade(image, deg.profile_harsh, rng))
    # A harsh scan is grey (low mean) and noisy (non-zero std on a flat page).
    assert out.mean() < 250
    assert out.std() > 1.0


def test_rotation_is_applied() -> None:
    rng = np.random.default_rng(0)
    image = Image.new("RGB", (300, 300), (255, 255, 255))
    out = deg.degrade(image, deg.profile_harsh, rng)
    # Rotation expands the canvas, so the output is larger than the input.
    assert out.width >= 300 and out.height >= 300


def test_random_profile_is_bounded() -> None:
    rng = np.random.default_rng(3)
    for _ in range(50):
        profile = deg.random_profile(rng)
        assert -3.0 <= profile.rotation_deg <= 3.0
        assert 0.0 <= profile.contrast <= 1.0
        assert 20 <= profile.jpeg_quality <= 100


def test_severity_zero_is_almost_clean() -> None:
    rng = np.random.default_rng(1)
    profile = deg.random_profile(rng, severity=0.0)
    assert profile.rotation_deg == 0.0
    assert profile.blur_kernel == 0
    assert profile.noise_sigma == 0.0
    assert profile.contrast == 1.0


# --- catalog sanity ----------------------------------------------------------


def test_every_diagnosis_typical_test_exists() -> None:
    for diagnosis in DIAGNOSES:
        for name in diagnosis.typical_tests:
            assert name in LAB_TESTS_BY_NAME, f"{diagnosis.code} references unknown test {name}"


def test_flag_for_detects_critical_values() -> None:
    assert LAB_TESTS_BY_NAME["Fasting Glucose"].flag_for(450) == "CRIT"
    assert LAB_TESTS_BY_NAME["Fasting Glucose"].flag_for(30) == "CRIT"
    assert LAB_TESTS_BY_NAME["Fasting Glucose"].flag_for(120) == "H"
    assert LAB_TESTS_BY_NAME["Fasting Glucose"].flag_for(85) == "N"
    assert LAB_TESTS_BY_NAME["Fasting Glucose"].flag_for(50) == "L"


def test_lab_test_codes_are_unique() -> None:
    codes = [t.code for t in LAB_TESTS]
    assert len(codes) == len(set(codes))

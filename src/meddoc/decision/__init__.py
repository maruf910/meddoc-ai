"""M7: the decision engine.

The rule engine decides *whether a claim violates policy*. The
decision engine decides *what to do with it* -- and, just as
importantly, what to tell the human who has to act on it.

The two are separate because they are different kinds of thing. The
ruleset is pure: same context in, same findings out. The decision
layer is where business policy lives -- escalation thresholds, the
cost of a human touch, the audit trail.

The one safety property: the decision engine can raise a decision to
REVIEW, but it can never lower one. No pipeline metadata can turn a
policy rejection into an approval.
"""

from meddoc.decision.engine import (
    ICD_MIN_CONFIDENCE,
    ICD_MIN_MARGIN,
    MAX_MISSING_FIELDS,
    OCR_MIN_CONFIDENCE,
    DecisionEngine,
    DecisionResult,
    StageTiming,
)

__all__ = [
    "DecisionEngine",
    "DecisionResult",
    "ICD_MIN_CONFIDENCE",
    "ICD_MIN_MARGIN",
    "MAX_MISSING_FIELDS",
    "OCR_MIN_CONFIDENCE",
    "StageTiming",
]

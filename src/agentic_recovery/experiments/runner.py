from random import Random
from ..config import digest
from .design import attribution, attribution_design, matrix

POLICIES = [
    "always_retry",
    "never_retry",
    "match_content",
    "intent_or_abstain",
    "prefer_origin",
]

def plans(stage, seeds=None, repeats=1):
    if stage == "validation":
        scenarios = list(matrix(183, True)) + attribution_design(
            [101, 202, 303, 404], POLICIES
        )
    elif stage == "robustness":
        scenarios = list(matrix(901, True)) + attribution_design(
            [501, 602, 703, 804], POLICIES
        )
    elif stage in ("pilot", "confirmatory", "local_feasibility"):
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("missing or duplicate seeds")
        scenarios = attribution_design(seeds, ["model"], repeats)
    else:
        raise ValueError(stage)
    if stage in ("validation", "robustness"):
        Random(592).shuffle(scenarios)
    return scenarios

def flatten(r):
    return dict(
        run_id=r["run_id"],
        batch=r["batch"],
        status=r["status"],
        exclusion_reason=r["exclusion_reason"],
        **r["scenario"],
        **r["metrics"],
    )

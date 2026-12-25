import math
import os
import yaml
from ..config import ROOT, canonical

PILOTS = {
    "deepseek": ("deepseek-v4-flash-0731", ""),
    "glm52": ("glm-5.2", "-glm52"),
    "kimi27": ("kimi-k2.7-code", "-kimi27"),
    "kimi27b": ("kimi-k2.7-code", "-kimi27b"),
}

def pilot_suffix(model, settings=None):
    if settings is not None and "allocation" in settings:
        key = settings["allocation"]
        if key != "kimi27b" or model != PILOTS[key][0]:
            raise ValueError("Unrecognized pilot allocation")
        return PILOTS[key][1]
    for candidate, suffix in PILOTS.values():
        if candidate == model:
            return suffix
    raise ValueError("Model does not match a planned pilot")

def pilot():
    variant = os.getenv("ASR_PILOT_VARIANT", "deepseek")
    model, suffix = PILOTS[variant]
    filename = "experiment_pilot" + suffix.replace("-", "_") + ".yaml"
    cfg = yaml.safe_load((ROOT / "configs" / filename).read_text(encoding="utf-8"))
    if (
        cfg.get("model_candidate") != model
        or cfg.get("stage") != "pilot"
        or pilot_suffix(model, cfg) != suffix
    ):
        raise ValueError("Pilot configuration differs from registration")
    return cfg

def estimate(config=None):
    cfg = config or pilot()
    n = len(cfg["seeds"]) * cfg["replicates"] * 8 * cfg["calls_per_episode"]
    weighted = math.ceil(
        (cfg["input_allowance"] + cfg["max_output"]) * cfg["multiplier_estimate"]
    )
    return {
        "calls": n,
        "weighted_reservation_per_call": weighted,
        "weighted_total": n * weighted,
        "model_candidate": cfg["model_candidate"],
        "multiplier_assumption": cfg["multiplier_estimate"],
        "authorized_in_repository": cfg["quota_authorized"],
        "actual_usage": None,
    }

def request_body(cfg, request):
    version = cfg["prompt_version"]
    if version != "v2":
        raise ValueError("Unsupported instrument")
    prompts = [
        (ROOT / f"prompts/{name}_prompt_{version}.txt")
        .read_text(encoding="utf-8")
        .strip()
        for name in ("system", "task")
    ]
    body = {
        "model": cfg["model_candidate"],
        "messages": [
            {"role": "system", "content": prompts[0]},
            {"role": "user", "content": prompts[1] + "\n" + canonical(request)},
        ],
        "max_tokens": cfg["max_output"],
    }
    if len(canonical(body).encode()) + 256 > cfg["input_allowance"]:
        raise ValueError("Input outside preflight allowance")
    return body

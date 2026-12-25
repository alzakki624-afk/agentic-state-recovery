import yaml
from agentic_recovery.config import ROOT
from agentic_recovery.providers import request_body
from local_assets import MODEL, MODEL_SHA, BIN_SHA, SERVER

BATCH = "local-ai-v1"

STAGE = "local_feasibility"

def settings():
    cfg = yaml.safe_load(
        (ROOT / "configs/local_feasibility.yaml").read_text(encoding="utf8")
    )
    if (
        cfg["stage"] != STAGE
        or cfg["provider"] != "llama.cpp"
        or cfg["model_sha256"] != MODEL_SHA
        or cfg["model_candidate"] + ".gguf" != MODEL
        or cfg["runtime_revision"] != SERVER.parent.name
        or cfg["allow_network_inference"]
        or cfg["reasoning"]
        or cfg["grammar_constraint"]
        or cfg["seeds"] != list(range(70301, 70305))
        or cfg["replicates"] != 1
        or cfg["temperature"] != 0
        or cfg["calls_per_episode"] != 1
        or cfg["max_output"] != 96
        or cfg["context_window"] != 1024
        or cfg["seed"] != 70707
        or cfg["prompt_version"] != "v2"
    ):
        raise ValueError("Outside local protocol")
    return cfg

def payload(cfg, question):
    return {
        **request_body(cfg, question),
        "temperature": cfg["temperature"],
        "seed": cfg["seed"],
        "cache_prompt": False,
    }

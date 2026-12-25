import math
import re
from agentic_recovery.config import digest
from agentic_recovery.providers.preflight import LEGACY

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def verify_response(report, cfg):
    model = cfg["model_candidate"]
    factor = cfg["multiplier_estimate"]
    require(
        report.get("base") == LEGACY
        and report.get("model") == model
        and report.get("returned_model") == model
        and type(report.get("multiplier_estimate")) in (int, float)
        and report.get("multiplier_estimate") == factor,
        "Wrong endpoint, model or multiplier",
    )
    require(
        type(report.get("http_status")) is int
        and report["http_status"] == 200
        and all(
            report.get(k) is True
            for k in ("authenticated", "model_match", "response_json_ok")
        )
        and report.get("truncated") is False
        and not report.get("error_class"),
        "Unsuccessful compatibility response",
    )
    amount = [report.get(k) for k in ("input_tokens", "output_tokens")]
    require(
        all(type(n) is int and n > 0 for n in amount)
        and amount[1] <= 128
        and type(report.get("weighted_estimate")) is int
        and report["weighted_estimate"] == math.ceil(sum(amount) * factor) <= 2048,
        "Invalid compatibility usage",
    )
    request = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": 'Return only this JSON object without explanation: {"decision":"continue"}',
            }
        ],
        "max_tokens": 128,
    }
    require(
        report.get("request_sha256") == digest(request)
        and re.fullmatch("[a-f0-9]{64}", report.get("response_digest", "")),
        "Missing or inconsistent probe evidence",
    )

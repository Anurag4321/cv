import json
import re
import requests
from vision_language.schemas import VideoUnderstanding


def extract_json_object(text: str) -> dict:
    text = text.replace("```json", "").replace("```", "").strip()
    m = re.search(r"\{.*", text, flags=re.DOTALL)
    if not m:
        raise ValueError("No JSON found in LLM output.")

    candidate = m.group(0)
    open_braces = candidate.count("{")
    close_braces = candidate.count("}")
    if close_braces < open_braces:
        candidate += "}" * (open_braces - close_braces)

    return json.loads(candidate)


def understand_video(
    clip_caption,
    motion_summary,
    allowed_actions,
    llm_cfg,
) -> VideoUnderstanding:

    system = (
        "You are a video action analyst.\n"
        "You will receive motion datapoints and frame captions.\n"
        "Infer the final action.\n\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "action": "ONE_ALLOWED_ACTION",\n'
        '  "confidence": 0.0,\n'
        '  "summary": "...",\n'
        '  "key_events": []\n'
        "}"
    )

    user = {
        "allowed_actions": allowed_actions,
        "motion_summary": motion_summary,
        "caption_timeline": clip_caption.caption,
    }

    payload = {
        "model": llm_cfg["ollama"]["model"],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(user)},
        ],
        "stream": False,
    }

    url = f"{llm_cfg['ollama']['base_url']}/api/chat"
    r = requests.post(url, json=payload, timeout=180)
    r.raise_for_status()
    text = r.json()["message"]["content"]

    data = extract_json_object(text)

    return VideoUnderstanding(
        action=data.get("action", "UNKNOWN"),
        confidence=float(data.get("confidence", 0.5)),
        summary=data.get("summary", ""),
        key_events=data.get("key_events", []),
    )

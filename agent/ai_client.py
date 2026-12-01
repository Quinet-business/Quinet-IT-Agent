"""AI client: shob AI call ekhan diye jabe. Provider bodlate hole config/ai.json e "provider" bodlao.
Key kokhono file e lekha hobe na, environment variable (GitHub Secret) theke ashbe.
"""
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = ROOT / "config" / "ai.json"


class AIError(Exception):
    pass


def _load_config():
    return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))


def _post(url, headers, payload, timeout):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _call_gemini(cfg, prompt, system, json_mode, timeout):
    key = os.environ.get(cfg["secret_env"], "")
    if not key:
        raise AIError(f"{cfg['secret_env']} set kora nei")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{cfg['model']}:generateContent"
    payload = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}
    if json_mode:
        payload["generationConfig"] = {"responseMimeType": "application/json"}
    out = _post(url, {"x-goog-api-key": key}, payload, timeout)
    try:
        return out["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError):
        raise AIError(f"Gemini unexpected response: {str(out)[:300]}")


def _call_groq(cfg, prompt, system, json_mode, timeout):
    key = os.environ.get(cfg["secret_env"], "")
    if not key:
        raise AIError(f"{cfg['secret_env']} set kora nei")
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload = {"model": cfg["model"], "messages": messages}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    out = _post("https://api.groq.com/openai/v1/chat/completions",
                {"Authorization": f"Bearer {key}"}, payload, timeout)
    try:
        return out["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        raise AIError(f"Groq unexpected response: {str(out)[:300]}")


PROVIDERS = {"gemini": _call_gemini, "groq": _call_groq}


def ask(prompt, system=None, json_mode=False):
    """AI ke prompt pathay, text ferot dey. json_mode=True hole JSON string ferot dey."""
    config = _load_config()
    name = config["provider"]
    if name not in PROVIDERS:
        raise AIError(f"Unknown provider: {name}")
    timeout = config.get("timeout_seconds", 60)
    retries = config.get("max_retries", 3)

    last_err = None
    for attempt in range(1, retries + 1):
        try:
            return PROVIDERS[name](config[name], prompt, system, json_mode, timeout)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            last_err = AIError(f"HTTP {exc.code}: {body}")
            if exc.code not in (429, 500, 503):  # retry shudhu limit/server error e
                raise last_err
        except (urllib.error.URLError, TimeoutError) as exc:
            last_err = AIError(f"Network error: {exc}")
        time.sleep(5 * attempt)
    raise last_err

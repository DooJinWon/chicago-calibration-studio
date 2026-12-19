"""Run vision prompts through an installed Ollama model on this computer."""

import base64
import http.client
import json
import os

MODEL = "qwen3-vl:2b-instruct"
HOST = "127.0.0.1"


def _request(route, payload=None, timeout=2):
    port = int(os.environ.get("CHICAGO_OLLAMA_PORT", "11434"))
    connection = http.client.HTTPConnection(HOST, port, timeout=timeout)
    try:
        body = json.dumps(payload) if payload is not None else None
        connection.request("POST" if body else "GET", route, body,
                           {"Content-Type": "application/json"} if body else {})
        response = connection.getresponse()
        raw = response.read(2_000_001)
        if response.status != 200 or len(raw) > 2_000_000:
            raise RuntimeError(f"Local Ollama returned HTTP {response.status} or an oversized response.")
        return json.loads(raw)
    except (OSError, http.client.HTTPException) as error:
        raise RuntimeError(f"Start local-only Ollama at {HOST}:{port} with {MODEL} installed.") from error
    finally:
        connection.close()


def model_ready():
    try:
        models = _request("/api/tags")["models"]
        return any(model.get("model") == MODEL and model.get("details", {}).get("format") == "gguf"
                   for model in models)
    except (RuntimeError, ValueError, KeyError, TypeError, AttributeError):
        return False


def ask(prompt, images, *, structured=True):
    if not model_ready():
        raise RuntimeError(f"Install {MODEL} in local Ollama and start Ollama with cloud features disabled.")
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt,
                      "images": [base64.b64encode(image).decode("ascii") for image in images]}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 850},
    }
    if structured:
        payload["format"] = "json"
    try:
        answer = _request("/api/chat", payload, timeout=240)["message"]["content"].strip()
        if not answer:
            raise ValueError("Empty response.")
        if not structured:
            return answer
        parsed = json.loads(answer)
        if not isinstance(parsed, dict):
            raise ValueError("Expected a JSON object.")
        return parsed
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        raise ValueError("The local vision model did not return a usable answer.") from error

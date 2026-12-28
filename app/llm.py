"""LLM providers. Default is Ollama: free, local, and the papers never leave
the machine. "openai" works with any OpenAI-compatible endpoint (e.g. Groq's
free tier); "none" disables generation so the app still works in extractive mode."""
import json
import re

import httpx

from . import config


class LLMUnavailable(Exception):
    pass


def provider():
    return config.LLM_PROVIDER


def status():
    if provider() == "none":
        return {"provider": "none", "available": False, "detail": "Extractive mode (no LLM configured)."}
    if provider() == "openai":
        ok = bool(config.OPENAI_API_KEY)
        return {"provider": "openai", "model": config.OPENAI_MODEL, "available": ok,
                "detail": "API key set" if ok else "OPENAI_API_KEY not set"}
    try:
        r = httpx.get(f"{config.OLLAMA_URL}/api/tags", timeout=3)
        names = [m["name"] for m in r.json().get("models", [])]
        ok = any(n.split(":")[0] == config.OLLAMA_MODEL.split(":")[0] for n in names)
        return {"provider": "ollama", "model": config.OLLAMA_MODEL, "available": ok,
                "detail": "ready" if ok else f"model not pulled; run: ollama pull {config.OLLAMA_MODEL}"}
    except Exception:
        return {"provider": "ollama", "model": config.OLLAMA_MODEL, "available": False,
                "detail": "Ollama is not running (start the Ollama app)."}


def chat(system, user, json_mode=False, temperature=0.1, max_tokens=None):
    if provider() == "none":
        raise LLMUnavailable("No LLM configured")
    try:
        if provider() == "openai":
            if not config.OPENAI_API_KEY:
                raise LLMUnavailable("OPENAI_API_KEY not set")
            body = {"model": config.OPENAI_MODEL, "temperature": temperature,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
            if json_mode:
                body["response_format"] = {"type": "json_object"}
            r = httpx.post(f"{config.OPENAI_BASE_URL}/chat/completions", json=body, timeout=config.LLM_TIMEOUT,
                           headers={"Authorization": f"Bearer {config.OPENAI_API_KEY}"})
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        options = {"temperature": temperature, "num_ctx": 8192}
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        body = {"model": config.OLLAMA_MODEL, "stream": False,
                "options": options,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if json_mode:
            body["format"] = "json"
        r = httpx.post(f"{config.OLLAMA_URL}/api/chat", json=body, timeout=config.LLM_TIMEOUT)
        r.raise_for_status()
        return r.json()["message"]["content"]
    except LLMUnavailable:
        raise
    except httpx.HTTPError as e:
        raise LLMUnavailable(f"LLM request failed: {e}") from e


def parse_json(text):
    """Tolerant JSON parse: small models sometimes wrap JSON in prose or fences."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return None

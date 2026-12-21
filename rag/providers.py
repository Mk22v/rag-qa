"""Explicit model clients. No provider discovery on startup or during local search."""

import json
import os
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

GEMINI_DEFAULT = "gemini-3.5-flash-lite"
OLLAMA_DEFAULT = "llama3.2"
LOCAL = "http://127.0.0.1:11434/api"


class ProviderError(Exception):
    """Safe message to show in the CLI and web app."""


def _post(url, payload, headers=None, timeout=30):
    request = Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
            if not isinstance(result, dict):
                raise ValueError
            return result
    except HTTPError as e:
        reason = {
            400: "Provider rejected the request. Check model and settings.",
            401: "Check provider credentials.",
            403: "Check provider permissions.",
            404: "Model unavailable. Check the selected model or install it locally.",
            429: "Rate limit reached. Try again later.",
        }.get(e.code, "Provider service error.")
        raise ProviderError(reason) from None
    except TimeoutError:
        raise ProviderError("The provider timed out.") from None
    except (URLError, OSError):
        raise ProviderError("Could not connect to the selected provider.") from None
    except (TypeError, ValueError):
        raise ProviderError("Invalid provider response.") from None


def generate(backend, prompt):
    if backend == "ollama":
        model = os.getenv("OLLAMA_MODEL") or OLLAMA_DEFAULT
        info = _post(LOCAL + "/show", {"model": model}, timeout=5)
        if not info or info.get("error"):
            raise ProviderError("Install the selected Ollama model first.")
        result = _post(
            LOCAL + "/generate",
            {"model": model, "prompt": prompt, "stream": False, "format": "json"},
            timeout=60,
        )
        answer = result.get("response")
    elif backend == "gemini":
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if not key:
            raise ProviderError("Set GEMINI_API_KEY to use Gemini.")
        model = os.getenv("GEMINI_MODEL") or GEMINI_DEFAULT
        if (
            not re.fullmatch(r"[A-Za-z0-9._-]+", model)
            or not key.isascii()
            or not key.isprintable()
        ):
            raise ProviderError("Check Gemini model and credentials.")
        result = _post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json"},
            },
            {"x-goog-api-key": key},
        )
        try:
            parts = result["candidates"][0]["content"]["parts"]
            answer = "".join(p["text"] for p in parts if not p.get("thought") and "text" in p)
        except (KeyError, TypeError, AttributeError, IndexError):
            raise ProviderError("Gemini returned no usable answer.") from None
    else:
        raise ValueError("Unknown generation backend.")
    if not isinstance(answer, str) or not answer.strip():
        raise ProviderError("Empty provider response.")
    return answer

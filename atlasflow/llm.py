"""Request-scoped chat gateway with local Groq fallback."""
import json
from dataclasses import dataclass, replace
from time import sleep, perf_counter
from atlasflow.streaming import stage, sink, emit
from typing import Any

import requests

from atlasflow.config import get_settings
from atlasflow.telemetry import span, log, offline, use_local

ENDPOINTS = {
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "openai": "https://api.openai.com/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
    "anthropic": "https://api.anthropic.com/v1/messages",
    "ollama": "http://127.0.0.1:11434/v1/chat/completions",
}


@dataclass
class Reply:
    content: str
    usage_metadata: dict


class LocalUnavailable(RuntimeError):
    pass


def read_stream(response, started):
    parts, usage, timings = [], {}, {}
    try:
        for line in response.iter_lines(chunk_size=1):
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            packet = json.loads(raw)
            if packet.get("error"):
                raise ValueError
            usage = packet.get("usage") or (packet.get("x_groq") or {}).get("usage") or usage
            for choice in packet.get("choices", []):
                text = (choice.get("delta") or {}).get("content")
                if isinstance(text, str) and text:
                    if not parts:
                        timings["first_delta_ms"] = round((perf_counter() - started) * 1000, 1)
                    parts.append(text)
                    emit("delta", text)
        else:
            raise ValueError
        if not parts:
            raise ValueError
        for k, v in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens")):
            if isinstance(usage.get(v), int):
                timings[k] = usage[v]
        return Reply("".join(parts).strip(), timings)
    except (ValueError, TypeError, AttributeError, requests.RequestException):
        emit("reset", None)
        raise RuntimeError("Incomplete model stream") from None
    finally:
        response.close()


def read_anthropic_stream(response, started):
    parts = []
    usage = {}
    timings = {}
    try:
        for line in response.iter_lines():
            if not line or not line.startswith(b"data: "):
                continue
            packet = json.loads(line[6:])
            kind = packet.get("type")
            if kind == "error":
                raise ValueError
            if kind == "message_start":
                usage.update((packet.get("message") or {}).get("usage") or {})
            elif kind == "message_delta":
                usage.update(packet.get("usage") or {})
            elif kind == "content_block_delta":
                delta = packet.get("delta") or {}
                value = delta.get("text") if delta.get("type") == "text_delta" else None
                if isinstance(value, str) and value:
                    if not parts:
                        timings["first_delta_ms"] = round((perf_counter() - started) * 1000, 1)
                    parts.append(value)
                    emit("delta", value)
        if not parts:
            raise ValueError
        for field in ("input_tokens", "output_tokens"):
            if isinstance(usage.get(field), int):
                timings[field] = usage[field]
        return Reply("".join(parts).strip(), timings)
    except (ValueError, TypeError, AttributeError, requests.RequestException):
        emit("reset", None)
        raise RuntimeError("Incomplete model stream") from None
    finally:
        response.close()


class Gateway:
    def __init__(self, settings):
        route = settings.route
        self.provider = route["provider"]
        self.model = route["model"]
        self._key = {"groq": settings.groq_api_key, "openai": settings.openai_api_key,
                     "openrouter": settings.openrouter_api_key,
                     "anthropic": settings.anthropic_api_key,
                     "ollama": ""}[self.provider]
        if not self._key and self.provider != "ollama":
            raise RuntimeError(f"Missing {self.provider.upper()}_API_KEY")

    def invoke(self, messages, json_mode=False):
        if self.provider in ("groq", "anthropic"):
            if not offline():
                try:
                    return self._send(messages, json_mode)
                except RuntimeError as cloud_error:
                    use_local()
                    log(self.provider.title(), status="fallback", target="ollama")
                    try:
                        return Gateway(replace(get_settings(), provider="ollama")).invoke(messages, json_mode)
                    except LocalUnavailable:
                        raise RuntimeError(f"{self.provider.title()} failed and local fallback is unavailable") from cloud_error
            return Gateway(replace(get_settings(), provider="ollama")).invoke(messages, json_mode)
        if self.provider == "ollama":
            use_local()
            try:
                with span("Ollama / " + self.model):
                    return self._send(messages, json_mode)
            except RuntimeError as exc:
                raise LocalUnavailable("Local inference failed") from exc
        return self._send(messages, json_mode)

    def _send(self, messages, json_mode, max_tokens=None):
        if self.provider == "anthropic":
            return self._send_anthropic(messages, json_mode, max_tokens=max_tokens)
        local = self.provider == "ollama"
        headers = {"Authorization": f"Bearer {self._key}"} if self._key else {}
        body = {"model": self.model, "messages": messages, "temperature": 0, "stream": False}
        if local:
            body["max_tokens"] = 320 if json_mode else 720
            body["temperature"] = 0.25
            if messages and messages[0]["content"].startswith("Offline trip outline"):
                fields = ["sights", "food", "lodging"]
                body["response_format"] = {"type": "json_schema", "json_schema": {
                    "name": "ideas", "schema": {"type": "object", "required": fields,
                    "properties": {k: {"type": "string", "maxLength": 150} for k in fields},
                    "additionalProperties": False}}}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
            if local:
                body["messages"] = [
                    {"role":"system", "content":"Classify topic only. Trips, transport, sightseeing, food and lodging are travel, even if dates, budget or spelling are unclear. Harmful requests are unsafe. Other topics are unrelated."},
                    {"role":"user", "content":messages[-1]["content"].split("Request: ", 1)[-1]},
                ] if messages else messages
                body["response_format"] = {"type": "json_schema", "json_schema": {
                    "name": "travel_check", "schema": {"type": "object",
                    "properties": {"topic": {"type": "string", "enum": ["travel", "unrelated", "unsafe"]}},
                    "required": ["topic"], "additionalProperties": False}}}
        streaming = bool(sink.get() and stage.get() in {"planner", "finalizer"} and "response_format" not in body)
        if streaming:
            body["stream"] = True
            if self.provider == "openai":
                body["stream_options"] = {"include_usage": True}
        started = perf_counter()
        with requests.Session() as session:
            if local:
                session.trust_env = False
            for attempt in range(2):
                log("model request", provider=self.provider, model=self.model, attempt=attempt + 1, json_mode=json_mode)
                try:
                    response = session.post(ENDPOINTS[self.provider], headers=headers, json=body, stream=streaming,
                                            timeout=(4, 180 if local else 35), allow_redirects=False)
                except requests.ConnectionError:
                    if not attempt and not local:
                        sleep(0.5)
                        continue
                    raise RuntimeError("Model connection failed") from None
                except requests.RequestException:
                    raise RuntimeError("Model request failed") from None
                log("model response", http=response.status_code)
                if response.status_code != 200 and streaming:
                    response.close()
                if response.status_code in (429, 502, 503, 504) and not attempt:
                    sleep(1)
                    continue
                if response.status_code != 200:
                    raise RuntimeError(f"Model returned HTTP {response.status_code}")
                if streaming:
                    return read_stream(response, started)
                break
        try:
            data = response.json()
            text = data["choices"][0]["message"]["content"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError
            usage = data.get("usage") or {}
            return Reply(text.strip(), {k: usage[v] for k, v in
                         (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens"))
                         if isinstance(usage.get(v), int)})
        except (ValueError, IndexError, KeyError, TypeError):
            raise RuntimeError("Invalid chat response") from None

    def _send_anthropic(self, messages, json_mode, max_tokens=None):
        system = "\n".join(str(item["content"]) for item in messages if item["role"] == "system")
        if json_mode:
            system += "\nReturn only one valid JSON object with no surrounding text."
        turns = [{"role": item["role"], "content": item["content"]}
                 for item in messages if item["role"] in ("user", "assistant")]
        body = {"model": self.model, "max_tokens": max_tokens or (1024 if json_mode else 8192),
                "messages": turns, "stream": bool(sink.get() and stage.get() in {"planner", "finalizer"} and not json_mode)}
        if system:
            body["system"] = system
        headers = {"x-api-key": self._key, "anthropic-version": "2026-10-21"}
        started = perf_counter()
        with requests.Session() as session:
            for attempt in range(2):
                log("model request", provider=self.provider, model=self.model, attempt=attempt + 1,
                    json_mode=json_mode)
                try:
                    response = session.post(ENDPOINTS[self.provider], headers=headers, json=body,
                                            stream=body["stream"], timeout=(4, 60), allow_redirects=False)
                except requests.RequestException:
                    raise RuntimeError("Model request failed") from None
                log("model response", http=response.status_code)
                if response.status_code in (429, 502, 503, 504) and not attempt:
                    response.close()
                    sleep(1)
                    continue
                if response.status_code != 200:
                    response.close()
                    raise RuntimeError(f"Model returned HTTP {response.status_code}")
                if body["stream"]:
                    return read_anthropic_stream(response, started)
                break
        try:
            data = response.json()
            content = "".join(block.get("text", "") for block in data["content"]
                              if block.get("type") == "text")
            if not content.strip():
                stop_reason = str(data.get("stop_reason", "unknown"))[:64]
                block_types = ",".join(str(block.get("type", "unknown"))[:32]
                                       for block in data.get("content", []) if isinstance(block, dict))[:128]
                raise RuntimeError(
                    f"Anthropic returned no text (stop_reason={stop_reason}, blocks={block_types or 'none'})"
                )
            usage = data.get("usage") or {}
            return Reply(content.strip(), {key: usage[key] for key in ("input_tokens", "output_tokens")
                                           if isinstance(usage.get(key), int)})
        except (ValueError, IndexError, KeyError, TypeError):
            raise RuntimeError("Invalid chat response") from None


def get_llm():
    return Gateway(get_settings())


def complete(system: str, prompt: str, *, json_mode=False) -> str:
    model = get_llm()
    with span("LLM") as event:
        event.update(get_settings().route)
        try:
            result = model.invoke([{"role": "system", "content": system},
                                   {"role": "user", "content": prompt}], json_mode=json_mode)
        finally:
            if offline():
                event.update(provider="ollama", model=get_settings().ollama_model)
        event.update(result.usage_metadata)
    return result.content


def complete_json(system: str, prompt: str) -> dict[str, Any]:
    raw = complete(system, prompt, json_mode=True)
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Model response did not contain a JSON object.")
    return json.loads(raw[start : end + 1])

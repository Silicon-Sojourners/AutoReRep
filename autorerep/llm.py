"""Decoupled protocol, endpoint, provider and model adapters with minimal dependencies."""

from __future__ import annotations

import json
import posixpath
import re
from dataclasses import dataclass
from time import sleep
from typing import Any, Literal
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_openai import ChatOpenAI
from pydantic import ConfigDict, Field

ProviderName = Literal["deepseek", "openai", "custom"]
ProtocolName = Literal[
    "openai_chat",
    "openai_responses",
    "anthropic_messages",
    "google_gemini",
]

PROVIDERS: tuple[ProviderName, ...] = ("deepseek", "openai", "custom")
PROTOCOLS: tuple[ProtocolName, ...] = (
    "openai_chat",
    "openai_responses",
    "anthropic_messages",
    "google_gemini",
)

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
OPENAI_BASE_URL = "https://api.openai.com/v1"
ANTHROPIC_BASE_URL = "https://api.anthropic.com"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"
ANTHROPIC_VERSION = "2023-06-01"
NO_AUTH_SENTINEL = "no-auth"

PROTOCOL_DEFAULTS: dict[ProtocolName, str] = {
    "openai_chat": OPENAI_BASE_URL,
    "openai_responses": OPENAI_BASE_URL,
    "anthropic_messages": ANTHROPIC_BASE_URL,
    "google_gemini": GEMINI_BASE_URL,
}

PRESETS: dict[str, dict[str, Any]] = {
    "deepseek": {
        "provider": "deepseek",
        "protocol": "openai_chat",
        "base_url": DEEPSEEK_BASE_URL,
        "default_model": "deepseek-flash",
        "models": ["deepseek-flash", "deepseek-v4-pro"],
    },
    "openai": {
        "provider": "openai",
        "protocol": "openai_responses",
        "base_url": OPENAI_BASE_URL,
        "default_model": "gpt-6.3-astra",
        "models": [
            "gpt-6.3-astra",
            "gpt-6.2-sol",
            "gpt-6.2-terra",
            "gpt-6-luna",
            "gpt-5.6-luna",
        ],
    },
}

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.S | re.I)
_INNER_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?\s*```", re.S | re.I)
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504, 529})
_GEMINI_ALLOWED_FORMATS = frozenset({"enum", "date-time", "float", "double", "int32", "int64"})
_GEMINI_SCHEMA_KEYS = frozenset(
    {
        "type",
        "format",
        "description",
        "nullable",
        "enum",
        "items",
        "properties",
        "required",
        "anyOf",
        "minimum",
        "maximum",
        "minItems",
        "maxItems",
        "minProperties",
        "maxProperties",
        "propertyOrdering",
    }
)


@dataclass(frozen=True)
class ModelEndpoint:
    provider: ProviderName
    protocol: ProtocolName
    base_url: str
    model: str
    no_auth: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "protocol": self.protocol,
            "base_url": self.base_url,
            "no_auth": self.no_auth,
        }


def is_openai_model(model: str) -> bool:
    return model.strip().startswith(("gpt-", "o1", "o3", "o4"))


def is_deepseek_model(model: str) -> bool:
    return model.strip().lower().startswith("deepseek")


def is_anthropic_model(model: str) -> bool:
    return model.strip().lower().startswith("claude-")


def is_gemini_model(model: str) -> bool:
    lower = model.strip().lower()
    return lower.startswith(("gemini-", "models/gemini-"))


def infer_provider(model: str) -> ProviderName:
    if is_openai_model(model):
        return "openai"
    if is_deepseek_model(model):
        return "deepseek"
    return "custom"


def infer_protocol(model: str, provider: str | None = None) -> ProtocolName:
    if provider == "openai":
        return "openai_responses"
    if provider == "deepseek":
        return "openai_chat"
    if is_anthropic_model(model):
        return "anthropic_messages"
    if is_gemini_model(model):
        return "google_gemini"
    if is_openai_model(model):
        return "openai_responses"
    return "openai_chat"


def default_base_url(provider: ProviderName, protocol: ProtocolName) -> str:
    if provider in PRESETS:
        return str(PRESETS[provider]["base_url"])
    return PROTOCOL_DEFAULTS[protocol]


def resolve_endpoint(
    model: str,
    *,
    provider: str | None = None,
    protocol: str | None = None,
    base_url: str | None = None,
    no_auth: bool | None = None,
) -> ModelEndpoint:
    clean_model = (model or "").strip()
    clean_url = (base_url or "").strip().rstrip("/")
    if provider in PROVIDERS:
        resolved_provider: ProviderName = provider
    else:
        inferred = infer_provider(clean_model)
        if inferred in PRESETS:
            preset = PRESETS[inferred]
            custom_url = bool(
                clean_url
                and endpoint_scope(clean_url)
                != endpoint_scope(str(preset["base_url"]))
            )
            custom_protocol = bool(
                protocol in PROTOCOLS and protocol != preset["protocol"]
            )
            if custom_url or custom_protocol or bool(no_auth):
                resolved_provider = "custom"
            else:
                resolved_provider = inferred
        else:
            resolved_provider = inferred
    if resolved_provider in PRESETS:
        # Presets lock protocol, official base URL, and require vendor credentials.
        preset = PRESETS[resolved_provider]
        return ModelEndpoint(
            provider=resolved_provider,
            protocol=preset["protocol"],
            base_url=str(preset["base_url"]).rstrip("/"),
            model=clean_model,
            no_auth=False,
        )
    resolved_protocol: ProtocolName = (
        protocol if protocol in PROTOCOLS else infer_protocol(clean_model, "custom")
    )
    resolved_url = clean_url or PROTOCOL_DEFAULTS[resolved_protocol]
    return ModelEndpoint(
        provider="custom",
        protocol=resolved_protocol,
        base_url=resolved_url.rstrip("/"),
        model=clean_model,
        no_auth=bool(no_auth),
    )


def endpoint_host(base_url: str) -> str:
    return (urlsplit(base_url).netloc or "").lower()


def endpoint_scope(base_url: str) -> str:
    """Normalize scheme, hostname, effective port, and base path for credential scoping."""
    raw = (base_url or "").strip()
    parts = urlsplit(raw)
    scheme = (parts.scheme or "").lower()
    hostname = (parts.hostname or "").lower()
    if not scheme or not hostname:
        return raw.lower().rstrip("/")
    try:
        port = parts.port
    except ValueError:
        return raw.lower().rstrip("/")
    if port is None:
        port = 443 if scheme == "https" else 80 if scheme == "http" else None
    host = f"[{hostname}]" if ":" in hostname else hostname
    origin = f"{scheme}://{host}:{port}" if port is not None else f"{scheme}://{host}"
    path = parts.path or ""
    if path:
        path = posixpath.normpath("/" + path.lstrip("/")).rstrip("/")
        if path == "/":
            path = ""
    return f"{origin}{path}"


def is_deepseek_endpoint(endpoint: ModelEndpoint) -> bool:
    if endpoint.protocol != "openai_chat":
        return False
    if endpoint.provider == "deepseek":
        return True
    host = (urlsplit(endpoint.base_url).hostname or "").lower()
    return host == "api.deepseek.com" or host.endswith(".deepseek.com")


def env_key_names(endpoint: ModelEndpoint) -> tuple[str, ...]:
    """Never leak official vendor keys to custom or third-party endpoints."""
    host = (urlsplit(endpoint.base_url).hostname or "").lower()
    if endpoint.provider == "deepseek" and host == "api.deepseek.com":
        return ("DEEPSEEK_API_KEY", "DS_APIKEY")
    if endpoint.provider == "openai" and host == "api.openai.com":
        return ("OPENAI_API_KEY",)
    return ("AUTOREREP_API_KEY",)


def key_slot(endpoint: ModelEndpoint) -> str:
    """Scope credentials by provider, normalized origin (scheme/host/port), and base path."""
    return f"{endpoint.provider}|{endpoint_scope(endpoint.base_url)}"


def _strip_json_fence(text: str) -> str:
    raw = (text or "").strip()
    if not raw:
        return text or ""
    try:
        json.loads(raw)
        return raw
    except ValueError:
        pass
    match = _FENCE_RE.match(raw)
    if match:
        return match.group(1).strip()
    for candidate in _INNER_FENCE_RE.findall(raw):
        cleaned = candidate.strip()
        try:
            json.loads(cleaned)
            return cleaned
        except ValueError:
            continue
    pos = raw.find("{")
    while pos != -1:
        try:
            value, end = json.JSONDecoder().raw_decode(raw[pos:])
            if isinstance(value, dict):
                return raw[pos : pos + end]
        except ValueError:
            pass
        pos = raw.find("{", pos + 1)
    return text


def normalize_ai_message(response: Any) -> Any:
    """Flatten Responses typed blocks and drop stateless server item IDs."""
    if isinstance(getattr(response, "content", None), list):
        response.content = response.text
    extra = getattr(response, "additional_kwargs", None)
    if isinstance(extra, dict):
        extra.pop("__openai_function_call_ids__", None)
        extra.pop("reasoning", None)
    return response


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(p for p in parts if p)
    return str(content) if content is not None else ""


def _openai_tool_spec(tool_obj: Any) -> dict[str, Any]:
    spec = convert_to_openai_tool(tool_obj)
    return spec["function"] if "function" in spec else spec


def _anthropic_url(base_url: str, path: str) -> str:
    root = base_url.rstrip("/")
    suffix = path.lstrip("/")
    if root.endswith("/v1"):
        return f"{root}/{suffix}"
    return f"{root}/v1/{suffix}"


def _gemini_root(base_url: str) -> str:
    root = base_url.rstrip("/")
    if root.endswith(("/v1beta", "/v1")):
        return root
    return f"{root}/v1beta"


def _gemini_model_path(model: str) -> str:
    clean = model.strip()
    return clean if clean.startswith("models/") else f"models/{clean}"


def _json_type_of(value: Any) -> str | None:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return None


def _sanitize_gemini_schema(
    schema: Any,
    *,
    defs: dict[str, Any] | None = None,
    seen_refs: frozenset[str] = frozenset(),
) -> Any:
    if not isinstance(schema, dict):
        return schema
    working = dict(schema)

    local_defs = dict(defs or {})
    for defs_key in ("$defs", "definitions"):
        raw_defs = working.pop(defs_key, None)
        if isinstance(raw_defs, dict):
            local_defs.update(raw_defs)

    ref = working.pop("$ref", None)
    if isinstance(ref, str):
        ref_name = (
            ref.removeprefix("#/$defs/").removeprefix("#/definitions/")
            if ref.startswith(("#/$defs/", "#/definitions/"))
            else ref
        )
        if ref_name in local_defs and ref_name not in seen_refs:
            target = dict(local_defs[ref_name])
            target.update(working)
            return _sanitize_gemini_schema(
                target, defs=local_defs, seen_refs=seen_refs | {ref_name}
            )
        working.setdefault("type", "object")

    # Merge allOf sub-schemas into a single object schema when possible.
    if "allOf" in working and isinstance(working["allOf"], list):
        sub_schemas = working.pop("allOf")
        merged_props: dict[str, Any] = dict(working.get("properties") or {})
        merged_req: list[str] = list(working.get("required") or [])
        for branch in sub_schemas:
            resolved_branch = _sanitize_gemini_schema(
                branch, defs=local_defs, seen_refs=seen_refs
            )
            if not isinstance(resolved_branch, dict):
                continue
            for k, v in resolved_branch.items():
                if k == "properties" and isinstance(v, dict):
                    merged_props.update(v)
                elif k == "required" and isinstance(v, list):
                    for item in v:
                        if item not in merged_req:
                            merged_req.append(item)
                elif k not in working:
                    working[k] = v
        if merged_props:
            working["properties"] = merged_props
            working.setdefault("type", "object")
        if merged_req:
            working["required"] = merged_req

    nullable = False
    for union_key in ("anyOf", "oneOf"):
        if union_key in working and isinstance(working[union_key], list):
            non_null = []
            for branch in working[union_key]:
                if isinstance(branch, dict) and branch.get("type") == "null":
                    nullable = True
                else:
                    non_null.append(branch)
            if len(non_null) == 1 and isinstance(non_null[0], dict):
                merged = {
                    k: v
                    for k, v in working.items()
                    if k not in {union_key, "default", "title", "$schema"}
                }
                merged.update(non_null[0])
                result = _sanitize_gemini_schema(
                    merged, defs=local_defs, seen_refs=seen_refs
                )
                if nullable and isinstance(result, dict):
                    result["nullable"] = True
                return result

    # Translate prefixItems (tuple schemas) to Gemini-supported items.
    prefix_items = working.pop("prefixItems", None)
    if isinstance(prefix_items, list) and prefix_items and "items" not in working:
        sanitized_prefix = [
            _sanitize_gemini_schema(sub, defs=local_defs, seen_refs=seen_refs)
            for sub in prefix_items
            if isinstance(sub, dict)
        ]
        if len(sanitized_prefix) == 1:
            working["items"] = sanitized_prefix[0]
        elif sanitized_prefix:
            unique: list[dict[str, Any]] = []
            for sub in sanitized_prefix:
                if sub not in unique:
                    unique.append(sub)
            working["items"] = unique[0] if len(unique) == 1 else {"anyOf": unique}

    # Translate dict[Literal[...], T] propertyNames enum into explicit properties.
    prop_names = working.pop("propertyNames", None)
    additional_props = working.get("additionalProperties")
    if (
        isinstance(prop_names, dict)
        and isinstance(prop_names.get("enum"), list)
        and "properties" not in working
    ):
        val_schema = (
            _sanitize_gemini_schema(
                additional_props, defs=local_defs, seen_refs=seen_refs
            )
            if isinstance(additional_props, dict)
            else {"type": "string"}
        )
        working["properties"] = {
            str(name): dict(val_schema) if isinstance(val_schema, dict) else val_schema
            for name in prop_names["enum"]
        }
        working.setdefault("type", "object")

    # Gemini v1beta Schema does not support exclusiveMinimum/exclusiveMaximum;
    # fall back to minimum/maximum if numeric and not already set.
    exc_min = working.pop("exclusiveMinimum", None)
    if isinstance(exc_min, (int, float)) and not isinstance(exc_min, bool):
        working.setdefault("minimum", exc_min)
    exc_max = working.pop("exclusiveMaximum", None)
    if isinstance(exc_max, (int, float)) and not isinstance(exc_max, bool):
        working.setdefault("maximum", exc_max)

    cleaned: dict[str, Any] = {}
    for key, value in working.items():
        if key == "const":
            cleaned["enum"] = [value]
            if "type" not in working and (inferred := _json_type_of(value)):
                cleaned["type"] = inferred
            continue
        if key == "format":
            if isinstance(value, str) and value in _GEMINI_ALLOWED_FORMATS:
                cleaned["format"] = value
            continue
        if key == "type" and isinstance(value, list):
            non_null = [t for t in value if t != "null"]
            if "null" in value:
                nullable = True
            if non_null:
                cleaned["type"] = non_null[0]
            continue
        if key == "properties" and isinstance(value, dict):
            props = {
                prop: _sanitize_gemini_schema(sub, defs=local_defs, seen_refs=seen_refs)
                for prop, sub in value.items()
            }
            if props:
                cleaned["properties"] = props
            continue
        if key == "items":
            cleaned["items"] = _sanitize_gemini_schema(
                value, defs=local_defs, seen_refs=seen_refs
            )
            continue
        if key == "oneOf" and isinstance(value, list):
            if "anyOf" not in cleaned:
                non_null = [
                    _sanitize_gemini_schema(sub, defs=local_defs, seen_refs=seen_refs)
                    for sub in value
                    if not (isinstance(sub, dict) and sub.get("type") == "null")
                ]
                if any(isinstance(sub, dict) and sub.get("type") == "null" for sub in value):
                    nullable = True
                if non_null:
                    cleaned["anyOf"] = non_null
            continue
        if key == "anyOf" and isinstance(value, list):
            non_null = [
                _sanitize_gemini_schema(sub, defs=local_defs, seen_refs=seen_refs)
                for sub in value
                if not (isinstance(sub, dict) and sub.get("type") == "null")
            ]
            if any(isinstance(sub, dict) and sub.get("type") == "null" for sub in value):
                nullable = True
            if non_null:
                cleaned["anyOf"] = non_null
            continue
        if key == "required" and isinstance(value, list):
            if value:
                cleaned["required"] = value
            continue
        if key in _GEMINI_SCHEMA_KEYS:
            cleaned[key] = value
    if nullable:
        cleaned["nullable"] = True
    return cleaned


def _format_anthropic_messages(
    messages: list[BaseMessage],
    *,
    json_mode: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    system_parts: list[str] = []
    formatted: list[dict[str, Any]] = []

    def append_turn(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if formatted and formatted[-1]["role"] == role:
            formatted[-1]["content"].extend(blocks)
        else:
            formatted.append({"role": role, "content": list(blocks)})

    for msg in messages:
        if isinstance(msg, SystemMessage):
            text = _message_text(msg.content).strip()
            if text:
                system_parts.append(text)
        elif isinstance(msg, HumanMessage):
            text = _message_text(msg.content)
            # Anthropic rejects whitespace-only text blocks.
            if text.strip():
                append_turn("user", [{"type": "text", "text": text}])
            elif not formatted or formatted[-1]["role"] != "user":
                append_turn("user", [{"type": "text", "text": "(empty)"}])
        elif isinstance(msg, AIMessage):
            blocks: list[dict[str, Any]] = []
            text = _message_text(msg.content)
            if text.strip():
                blocks.append({"type": "text", "text": text})
            for call in msg.tool_calls or []:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call.get("id") or f"toolu_{uuid4().hex[:20]}",
                        "name": call["name"],
                        "input": call.get("args") if isinstance(call.get("args"), dict) else {},
                    }
                )
            append_turn("assistant", blocks)
        elif isinstance(msg, ToolMessage):
            block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": msg.tool_call_id,
                "content": _message_text(msg.content),
            }
            if getattr(msg, "status", None) == "error":
                block["is_error"] = True
            append_turn("user", [block])
        else:
            text = _message_text(msg.content)
            if text.strip():
                append_turn("user", [{"type": "text", "text": text}])

    if json_mode:
        system_parts.append(
            "Respond with a single valid JSON object only. Do not wrap it in markdown code fences."
        )
    return "\n\n".join(system_parts), formatted


def _format_gemini_messages(
    messages: list[BaseMessage],
) -> tuple[str, list[dict[str, Any]]]:
    system_parts: list[str] = []
    contents: list[dict[str, Any]] = []
    tool_names: dict[str, str] = {}

    def append_turn(role: str, parts: list[dict[str, Any]]) -> None:
        if not parts:
            return
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].extend(parts)
        else:
            contents.append({"role": role, "parts": list(parts)})

    for msg in messages:
        if isinstance(msg, SystemMessage):
            text = _message_text(msg.content).strip()
            if text:
                system_parts.append(text)
        elif isinstance(msg, HumanMessage):
            text = _message_text(msg.content)
            if text:
                append_turn("user", [{"text": text}])
            elif not contents or contents[-1]["role"] != "user":
                append_turn("user", [{"text": "(empty)"}])
        elif isinstance(msg, AIMessage):
            parts: list[dict[str, Any]] = []
            text = _message_text(msg.content)
            if text:
                parts.append({"text": text})
            signatures = (msg.additional_kwargs or {}).get("gemini_thought_signatures") or {}
            for call in msg.tool_calls or []:
                cid = call.get("id") or ""
                if cid:
                    tool_names[cid] = call["name"]
                fc_part: dict[str, Any] = {
                    "functionCall": {
                        "name": call["name"],
                        "args": call.get("args") if isinstance(call.get("args"), dict) else {},
                    }
                }
                sig = signatures.get(cid) or call.get("thought_signature")
                if isinstance(sig, str) and sig:
                    fc_part["thoughtSignature"] = sig
                parts.append(fc_part)
            append_turn("model", parts)
        elif isinstance(msg, ToolMessage):
            name = msg.name or tool_names.get(msg.tool_call_id) or "tool"
            raw = _message_text(msg.content)
            try:
                parsed = json.loads(raw)
                response_obj = parsed if isinstance(parsed, dict) else {"result": parsed}
            except (ValueError, TypeError):
                response_obj = {"result": raw}
            append_turn(
                "user",
                [
                    {
                        "functionResponse": {
                            "name": name,
                            "response": response_obj,
                        }
                    }
                ],
            )
        else:
            text = _message_text(msg.content)
            if text:
                append_turn("user", [{"text": text}])

    return "\n\n".join(system_parts), contents


_NOOP_AUTH = httpx.Auth()
_AUTH_HEADERS = ("authorization", "x-api-key", "x-goog-api-key", "api-key")


def _strip_auth_header(request: httpx.Request) -> None:
    for header in _AUTH_HEADERS:
        request.headers.pop(header, None)


def _post_with_retry(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    timeout: float,
    max_retries: int,
    http_client: httpx.Client | None,
    no_auth: bool = False,
) -> dict[str, Any]:
    def send_once(client: httpx.Client) -> dict[str, Any]:
        if no_auth:
            req = httpx.Request(
                "POST",
                url,
                json=payload,
                headers=headers,
                extensions={"timeout": httpx.Timeout(timeout).as_dict()},
            )
            _strip_auth_header(req)
            res = client.send(req, auth=_NOOP_AUTH)
        else:
            res = client.post(url, json=payload, headers=headers, timeout=timeout)
        res.raise_for_status()
        return res.json()

    attempts = max(0, max_retries) + 1
    for attempt in range(attempts):
        try:
            if http_client is not None:
                return send_once(http_client)
            client_kwargs: dict[str, Any] = {"timeout": timeout}
            if no_auth:
                client_kwargs["auth"] = _NOOP_AUTH
            with httpx.Client(**client_kwargs) as client:
                return send_once(client)
        except httpx.HTTPStatusError as exc:
            if attempt + 1 < attempts and exc.response.status_code in _RETRYABLE_STATUS:
                sleep(0.6 * (attempt + 1))
                continue
            raise
        except httpx.TransportError:
            if attempt + 1 < attempts:
                sleep(0.6 * (attempt + 1))
                continue
            raise
    raise RuntimeError("Unreachable retry state")


class AnthropicMessagesChatModel(BaseChatModel):
    """Minimal LangChain ChatModel over Anthropic Messages API (/v1/messages)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: str
    api_key: str = ""
    base_url: str = ANTHROPIC_BASE_URL
    no_auth: bool = False
    timeout: float = 180.0
    max_retries: int = 1
    max_tokens: int = 8192
    anthropic_version: str = ANTHROPIC_VERSION
    http_client: httpx.Client | None = Field(default=None, exclude=True)

    @property
    def _llm_type(self) -> str:
        return "anthropic_messages"

    def bind_tools(
        self,
        tools: Any,
        *,
        tool_choice: Any = None,
        **kwargs: Any,
    ) -> Any:
        formatted = []
        for item in tools:
            fn = _openai_tool_spec(item)
            formatted.append(
                {
                    "name": fn["name"],
                    "description": fn.get("description", ""),
                    "input_schema": fn.get("parameters")
                    or {"type": "object", "properties": {}},
                }
            )
        bound: dict[str, Any] = {"tools": formatted, **kwargs}
        if tool_choice is not None:
            bound["tool_choice"] = tool_choice
        return self.bind(**bound)

    def _post(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        url = _anthropic_url(self.base_url, "messages")
        headers = {
            "anthropic-version": self.anthropic_version,
            "content-type": "application/json",
        }
        if self.api_key and not self.no_auth:
            headers["x-api-key"] = self.api_key
        return _post_with_retry(
            url,
            payload,
            headers,
            timeout=timeout,
            max_retries=self.max_retries,
            http_client=self.http_client,
            no_auth=self.no_auth,
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        tools = kwargs.get("tools")
        tool_choice = kwargs.get("tool_choice")
        response_format = kwargs.get("response_format")
        json_mode = (
            isinstance(response_format, dict)
            and response_format.get("type") in {"json_object", "json_schema"}
            and not tools
        )
        system_text, formatted_messages = _format_anthropic_messages(
            messages, json_mode=json_mode
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": int(kwargs.get("max_tokens") or self.max_tokens),
            "messages": formatted_messages,
        }
        if system_text:
            payload["system"] = system_text
        if stop:
            payload["stop_sequences"] = stop
        if tools:
            payload["tools"] = tools
            if isinstance(tool_choice, dict):
                payload["tool_choice"] = tool_choice
            elif isinstance(tool_choice, str):
                if tool_choice in {"required", "any"}:
                    payload["tool_choice"] = {"type": "any"}
                elif tool_choice == "auto":
                    payload["tool_choice"] = {"type": "auto"}
                elif tool_choice == "none":
                    payload["tool_choice"] = {"type": "none"}
                else:
                    payload["tool_choice"] = {"type": "tool", "name": tool_choice}

        timeout = float(kwargs.get("timeout") or self.timeout)
        body = self._post(payload, timeout)
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for block in body.get("content") or []:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                text_parts.append(str(block.get("text", "")))
            elif btype == "tool_use":
                tool_calls.append(
                    {
                        "name": block["name"],
                        "args": block.get("input") if isinstance(block.get("input"), dict) else {},
                        "id": block.get("id") or f"toolu_{uuid4().hex[:20]}",
                        "type": "tool_call",
                    }
                )
        content = "\n".join(p for p in text_parts if p)
        if json_mode and content:
            content = _strip_json_fence(content)
        usage_raw = body.get("usage") or {}
        in_tok = int(usage_raw.get("input_tokens") or 0)
        out_tok = int(usage_raw.get("output_tokens") or 0)
        ai_msg = AIMessage(
            content=content,
            tool_calls=tool_calls,
            usage_metadata={
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": in_tok + out_tok,
            },
            response_metadata={
                "model_name": body.get("model", self.model),
                "stop_reason": body.get("stop_reason"),
            },
        )
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])


class GoogleGeminiChatModel(BaseChatModel):
    """Minimal LangChain ChatModel over Google Gemini generateContent API."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: str
    api_key: str = ""
    base_url: str = GEMINI_BASE_URL
    no_auth: bool = False
    timeout: float = 180.0
    max_retries: int = 1
    http_client: httpx.Client | None = Field(default=None, exclude=True)

    @property
    def _llm_type(self) -> str:
        return "google_gemini"

    def bind_tools(
        self,
        tools: Any,
        *,
        tool_choice: Any = None,
        **kwargs: Any,
    ) -> Any:
        declarations = []
        for item in tools:
            fn = _openai_tool_spec(item)
            decl: dict[str, Any] = {
                "name": fn["name"],
                "description": fn.get("description", ""),
            }
            params = fn.get("parameters")
            if isinstance(params, dict) and params.get("properties"):
                decl["parameters"] = _sanitize_gemini_schema(params)
            declarations.append(decl)
        bound: dict[str, Any] = {"tools": declarations, **kwargs}
        if tool_choice is not None:
            bound["tool_choice"] = tool_choice
        return self.bind(**bound)

    def _post(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        root = _gemini_root(self.base_url)
        url = f"{root}/{_gemini_model_path(self.model)}:generateContent"
        headers = {"content-type": "application/json"}
        if self.api_key and not self.no_auth:
            headers["x-goog-api-key"] = self.api_key
        return _post_with_retry(
            url,
            payload,
            headers,
            timeout=timeout,
            max_retries=self.max_retries,
            http_client=self.http_client,
            no_auth=self.no_auth,
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        tools = kwargs.get("tools")
        tool_choice = kwargs.get("tool_choice")
        response_format = kwargs.get("response_format")
        json_mode = (
            isinstance(response_format, dict)
            and response_format.get("type") in {"json_object", "json_schema"}
            and not tools
        )

        system_text, contents = _format_gemini_messages(messages)
        payload: dict[str, Any] = {"contents": contents}
        if system_text:
            payload["systemInstruction"] = {"parts": [{"text": system_text}]}

        gen_cfg: dict[str, Any] = {}
        if stop:
            gen_cfg["stopSequences"] = stop
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        if gen_cfg:
            payload["generationConfig"] = gen_cfg

        if tools:
            payload["tools"] = [{"functionDeclarations": tools}]
            if isinstance(tool_choice, dict):
                if "functionCallingConfig" in tool_choice:
                    payload["toolConfig"] = tool_choice
                elif tool_choice.get("type") == "tool" and tool_choice.get("name"):
                    payload["toolConfig"] = {
                        "functionCallingConfig": {
                            "mode": "ANY",
                            "allowedFunctionNames": [tool_choice["name"]],
                        }
                    }
                elif (
                    tool_choice.get("type") == "function"
                    and isinstance(tool_choice.get("function"), dict)
                    and tool_choice["function"].get("name")
                ):
                    payload["toolConfig"] = {
                        "functionCallingConfig": {
                            "mode": "ANY",
                            "allowedFunctionNames": [tool_choice["function"]["name"]],
                        }
                    }
                elif tool_choice.get("type") in {"any", "required"}:
                    payload["toolConfig"] = {"functionCallingConfig": {"mode": "ANY"}}
                elif tool_choice.get("type") == "auto":
                    payload["toolConfig"] = {"functionCallingConfig": {"mode": "AUTO"}}
                elif tool_choice.get("type") == "none":
                    payload["toolConfig"] = {"functionCallingConfig": {"mode": "NONE"}}
            elif isinstance(tool_choice, str):
                if tool_choice in {"required", "any"}:
                    payload["toolConfig"] = {"functionCallingConfig": {"mode": "ANY"}}
                elif tool_choice == "auto":
                    payload["toolConfig"] = {"functionCallingConfig": {"mode": "AUTO"}}
                elif tool_choice == "none":
                    payload["toolConfig"] = {"functionCallingConfig": {"mode": "NONE"}}
                else:
                    payload["toolConfig"] = {
                        "functionCallingConfig": {
                            "mode": "ANY",
                            "allowedFunctionNames": [tool_choice],
                        }
                    }

        timeout = float(kwargs.get("timeout") or self.timeout)
        body = self._post(payload, timeout)
        candidates = body.get("candidates") or []
        if not candidates:
            block = (body.get("promptFeedback") or {}).get("blockReason")
            if block:
                raise ValueError(f"Gemini blocked request: {block}")
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        thought_signatures: dict[str, str] = {}
        for part in parts:
            if not isinstance(part, dict):
                continue
            if "text" in part and not part.get("thought"):
                text_parts.append(str(part["text"]))
            elif "functionCall" in part:
                fc = part["functionCall"]
                cid = fc.get("id") or f"call_{uuid4().hex[:20]}"
                sig = part.get("thoughtSignature") or part.get("thought_signature")
                if isinstance(sig, str) and sig:
                    thought_signatures[cid] = sig
                tool_calls.append(
                    {
                        "name": fc["name"],
                        "args": fc.get("args") if isinstance(fc.get("args"), dict) else {},
                        "id": cid,
                        "type": "tool_call",
                    }
                )
        content = "\n".join(p for p in text_parts if p)
        if json_mode and content:
            content = _strip_json_fence(content)
        usage_raw = body.get("usageMetadata") or {}
        in_tok = int(usage_raw.get("promptTokenCount") or 0)
        cand_tok = int(usage_raw.get("candidatesTokenCount") or 0)
        thought_tok = int(usage_raw.get("thoughtsTokenCount") or 0)
        out_tok = cand_tok + thought_tok
        total_tok = int(usage_raw.get("totalTokenCount") or (in_tok + out_tok))
        if total_tok > in_tok + out_tok:
            out_tok = total_tok - in_tok
        additional_kwargs: dict[str, Any] = {}
        if thought_signatures:
            additional_kwargs["gemini_thought_signatures"] = thought_signatures
        ai_msg = AIMessage(
            content=content,
            tool_calls=tool_calls,
            additional_kwargs=additional_kwargs,
            usage_metadata={
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": total_tok,
            },
            response_metadata={
                "model_name": body.get("modelVersion", self.model),
                "finish_reason": candidates[0].get("finishReason") if candidates else None,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])


class _NoAuthForwardTransport(httpx.BaseTransport):
    """Forward requests through a caller-supplied httpx.Client without sending auth."""

    def __init__(self, client: httpx.Client):
        self._client = client

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        _strip_auth_header(request)
        return self._client.send(request, auth=_NOOP_AUTH)


def _openai_http_kwargs(
    *,
    timeout: float,
    no_auth: bool,
    http_client: httpx.Client | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if "http_socket_options" in ChatOpenAI.model_fields:
        # Preserve httpx's native environment and OS system proxy auto-detection.
        kwargs["http_socket_options"] = ()
    if no_auth:
        if http_client is not None:
            kwargs["http_client"] = httpx.Client(
                transport=_NoAuthForwardTransport(http_client),
                timeout=timeout,
                auth=_NOOP_AUTH,
            )
        else:
            kwargs["http_client"] = httpx.Client(
                timeout=timeout,
                auth=_NOOP_AUTH,
                event_hooks={"request": [_strip_auth_header]},
            )
    elif http_client is not None:
        kwargs["http_client"] = http_client
    return kwargs


def build_chat_model(
    key: str,
    model: str,
    *,
    provider: str | None = None,
    protocol: str | None = None,
    base_url: str | None = None,
    no_auth: bool = False,
    http_client: httpx.Client | None = None,
) -> BaseChatModel:
    endpoint = resolve_endpoint(
        model,
        provider=provider,
        protocol=protocol,
        base_url=base_url,
        no_auth=no_auth,
    )
    effective_key = "" if endpoint.no_auth else key
    if endpoint.protocol == "anthropic_messages":
        return AnthropicMessagesChatModel(
            model=endpoint.model,
            api_key=effective_key,
            base_url=endpoint.base_url,
            no_auth=endpoint.no_auth,
            http_client=http_client,
        )
    if endpoint.protocol == "google_gemini":
        return GoogleGeminiChatModel(
            model=endpoint.model,
            api_key=effective_key,
            base_url=endpoint.base_url,
            no_auth=endpoint.no_auth,
            http_client=http_client,
        )
    openai_key = NO_AUTH_SENTINEL if endpoint.no_auth and not effective_key else effective_key
    if endpoint.protocol == "openai_responses":
        timeout = 240.0
        kwargs: dict[str, Any] = {
            "model": endpoint.model,
            "api_key": openai_key,
            "base_url": endpoint.base_url,
            "timeout": timeout,
            "max_retries": 1,
            "use_responses_api": True,
            "output_version": "v0",
            "store": False,
        }
        kwargs.update(
            _openai_http_kwargs(
                timeout=timeout,
                no_auth=endpoint.no_auth,
                http_client=http_client,
            )
        )
        return ChatOpenAI(**kwargs)
    timeout = 85.0 if is_deepseek_endpoint(endpoint) else 180.0
    kwargs = {
        "model": endpoint.model,
        "api_key": openai_key,
        "base_url": endpoint.base_url,
        "timeout": timeout,
        "max_retries": 1,
    }
    if is_deepseek_endpoint(endpoint):
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    kwargs.update(
        _openai_http_kwargs(
            timeout=timeout,
            no_auth=endpoint.no_auth,
            http_client=http_client,
        )
    )
    return ChatOpenAI(**kwargs)

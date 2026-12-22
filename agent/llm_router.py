from __future__ import annotations

import json
import os
import re
import secrets
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

SUPPORTED_PROVIDERS = ("gemini", "openrouter", "openai", "anthropic")

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-pro",
    "openrouter": "openai/gpt-4o",
    "openai": "gpt-4o",
    "anthropic": "claude-sonnet-4-20250514",
}

# Approximate USD cost per 1,000,000 tokens: (input_per_1m, output_per_1m)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "gemini-2.0-flash": (0.10, 0.40),
    "gpt-6.3-astra": (2.50, 10.00),
    "gpt-5": (1.25, 10.00),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "o3-mini": (1.10, 4.40),
    "claude-fable-5-2": (3.00, 15.00),
    "claude-sonnet-4": (3.00, 15.00),
    "claude-3-7-sonnet": (3.00, 15.00),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-5-haiku": (0.80, 4.00),
}

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


@dataclass
class ToolDef:
    """Provider-neutral tool definition using JSON Schema for parameters."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class ToolCall:
    """Normalized tool invocation emitted by any supported LLM provider."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    """Normalized single-turn response from any LLM provider."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    provider: str = "gemini"
    model_id: str = ""
    raw_finish_reason: str = ""


def estimate_cost_usd(model_id: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a model call from token counts."""
    low = (model_id or "").strip().lower()
    # Strip OpenRouter vendor prefix (e.g. "openai/gpt-6.3-astra" -> "gpt-6.3-astra")
    short = low.split("/", 1)[-1] if "/" in low else low
    in_rate, out_rate = (1.00, 4.00)
    for key, rates in MODEL_PRICING_PER_1M.items():
        if key in short or key in low:
            in_rate, out_rate = rates
            break
    cost = (max(0, int(input_tokens)) / 1_000_000.0) * in_rate + (
        max(0, int(output_tokens)) / 1_000_000.0
    ) * out_rate
    return round(cost, 6)


@dataclass
class UsageTracker:
    """Accumulates token, turn, and USD cost telemetry across an autonomous run."""

    provider: str
    model_id: str
    input_tokens: int = 0
    output_tokens: int = 0
    turns_used: int = 0
    estimated_cost_usd: float = 0.0

    def record(self, response: LLMResponse) -> None:
        self.turns_used += 1
        self.input_tokens += max(0, int(response.input_tokens or 0))
        self.output_tokens += max(0, int(response.output_tokens or 0))
        if response.model_id:
            self.model_id = response.model_id
        if response.provider:
            self.provider = response.provider
        self.estimated_cost_usd = estimate_cost_usd(
            self.model_id, self.input_tokens, self.output_tokens
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model_id": self.model_id,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
            "turns_used": self.turns_used,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
        }


def resolve_provider_and_model(
    provider: str | None = None,
    model_id: str | None = None,
) -> tuple[str, str]:
    """Resolve active LLM provider and model ID from explicit args or env vars."""
    raw_provider = (
        provider
        or os.getenv("AEGIS_MODEL_PROVIDER", "")
        or "gemini"
    ).strip().lower()
    if raw_provider not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported AEGIS_MODEL_PROVIDER='{raw_provider}'. "
            f"Choose one of: {', '.join(SUPPORTED_PROVIDERS)}."
        )

    resolved_model = (model_id or os.getenv("AEGIS_MODEL_ID", "")).strip()
    if not resolved_model:
        if raw_provider == "gemini":
            resolved_model = (
                os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_MODELS["gemini"]
            )
        else:
            resolved_model = DEFAULT_MODELS[raw_provider]
    return raw_provider, resolved_model


def _coerce_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {}
    return {}


def parse_json_fallback_tool_calls(
    text: str,
    valid_tool_names: set[str],
) -> list[ToolCall]:
    """Strict JSON fallback when a model emits tool calls as JSON text instead of native blocks."""
    if not text or not text.strip():
        return []

    candidates: list[str] = []
    for match in _JSON_FENCE_RE.finditer(text):
        candidates.append(match.group(1).strip())
    stripped = text.strip()
    if stripped.startswith(("{", "[")):
        candidates.append(stripped)
    else:
        brace_idx = stripped.find("{")
        if brace_idx != -1:
            candidates.append(stripped[brace_idx:])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue

        items = parsed if isinstance(parsed, list) else [parsed]
        extracted: list[ToolCall] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            name = str(item.get("tool") or item.get("name") or "").strip()
            if name not in valid_tool_names:
                continue
            args = item.get("arguments")
            if args is None:
                args = item.get("args")
            if args is None:
                args = item.get("input")
            extracted.append(
                ToolCall(
                    id=f"call_{secrets.token_hex(6)}",
                    name=name,
                    arguments=_coerce_args(args),
                )
            )
        if extracted:
            return extracted
    return []


class LLMRouter:
    """Model-agnostic tool-calling router supporting Gemini, OpenRouter, OpenAI, and Anthropic."""

    def __init__(
        self,
        *,
        provider: str | None = None,
        model_id: str | None = None,
        timeout_seconds: float = 90.0,
    ) -> None:
        self.provider, self.model_id = resolve_provider_and_model(provider, model_id)
        self.timeout_seconds = float(timeout_seconds)
        self.usage = UsageTracker(provider=self.provider, model_id=self.model_id)

    def _require_key(self, *env_names: str) -> str:
        for name in env_names:
            val = os.getenv(name, "").strip()
            if val:
                return val
        raise RuntimeError(
            f"Missing API key for provider '{self.provider}'. "
            f"Set one of: {', '.join(env_names)}."
        )

    def chat_with_tools(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[ToolDef],
        temperature: float = 0.0,
    ) -> LLMResponse:
        """Execute one tool-calling turn against the configured provider and record usage."""
        valid_names = {t.name for t in tools}

        if self.provider == "gemini":
            resp = self._call_gemini(
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
                temperature=temperature,
            )
        elif self.provider in ("openrouter", "openai"):
            resp = self._call_openai_compat(
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
                temperature=temperature,
            )
        elif self.provider == "anthropic":
            resp = self._call_anthropic(
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
                temperature=temperature,
            )
        else:
            raise ValueError(f"Unsupported provider '{self.provider}'.")

        if not resp.tool_calls and resp.text:
            fallback_calls = parse_json_fallback_tool_calls(resp.text, valid_names)
            if fallback_calls:
                resp.tool_calls = fallback_calls

        self.usage.record(resp)
        return resp

    # ------------------------------------------------------------------
    # Provider 1: Google Gemini (google-genai SDK)
    # ------------------------------------------------------------------
    def _call_gemini(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[ToolDef],
        temperature: float,
    ) -> LLMResponse:
        from google import genai
        from google.genai import types

        api_key = self._require_key("GEMINI_API_KEY", "GOOGLE_API_KEY")
        client = genai.Client(api_key=api_key)

        fn_decls = []
        for t in tools:
            try:
                fn_decls.append(
                    types.FunctionDeclaration(
                        name=t.name,
                        description=t.description,
                        parameters_json_schema=t.parameters,
                    )
                )
            except Exception:
                fn_decls.append(
                    types.FunctionDeclaration(
                        name=t.name,
                        description=t.description,
                        parameters=t.parameters,
                    )
                )

        gemini_tools = [types.Tool(function_declarations=fn_decls)]
        contents: list[types.Content] = []
        for msg in messages:
            role = msg.get("role", "user")
            if role == "user":
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=str(msg.get("content", "")))],
                    )
                )
            elif role == "assistant":
                parts: list[types.Part] = []
                if msg.get("content"):
                    parts.append(types.Part.from_text(text=str(msg["content"])))
                for tc in msg.get("tool_calls") or []:
                    parts.append(
                        types.Part.from_function_call(
                            name=tc["name"],
                            args=_coerce_args(tc.get("arguments")),
                        )
                    )
                if parts:
                    contents.append(types.Content(role="model", parts=parts))
            elif role == "tool":
                tool_name = str(msg.get("name", "tool"))
                result_text = str(msg.get("content", ""))
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_function_response(
                                name=tool_name,
                                response={"result": result_text},
                            )
                        ],
                    )
                )

        fallback_model = os.getenv("GEMINI_FALLBACK_MODEL", "").strip() or "gemini-2.5-flash"
        candidate_models = [self.model_id]
        if fallback_model and fallback_model != self.model_id:
            candidate_models.append(fallback_model)

        last_exc: Exception | None = None
        response = None
        used_model = self.model_id

        for model_name in candidate_models:
            try:
                cfg = types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    tools=gemini_tools,
                    temperature=temperature,
                )
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=cfg,
                )
                used_model = model_name
                break
            except Exception as exc:
                last_exc = exc
                continue

        if response is None:
            raise RuntimeError(f"Gemini tool call failed: {last_exc}") from last_exc

        text_chunks: list[str] = []
        tool_calls: list[ToolCall] = []
        finish_reason = ""

        candidates = getattr(response, "candidates", None) or []
        if candidates:
            cand = candidates[0]
            finish_reason = str(getattr(cand, "finish_reason", "") or "")
            content = getattr(cand, "content", None)
            for part in getattr(content, "parts", None) or []:
                fc = getattr(part, "function_call", None)
                if fc and getattr(fc, "name", None):
                    args_dict = dict(fc.args) if getattr(fc, "args", None) else {}
                    tool_calls.append(
                        ToolCall(
                            id=f"call_{secrets.token_hex(6)}",
                            name=str(fc.name),
                            arguments=args_dict,
                        )
                    )
                elif getattr(part, "text", None):
                    text_chunks.append(str(part.text))

        usage_meta = getattr(response, "usage_metadata", None)
        in_tok = int(getattr(usage_meta, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage_meta, "candidates_token_count", 0) or 0)

        return LLMResponse(
            text="\n".join(text_chunks).strip(),
            tool_calls=tool_calls,
            input_tokens=in_tok,
            output_tokens=out_tok,
            provider="gemini",
            model_id=used_model,
            raw_finish_reason=finish_reason,
        )

    # ------------------------------------------------------------------
    # Provider 2 & 3: OpenRouter & OpenAI (/chat/completions)
    # ------------------------------------------------------------------
    def _call_openai_compat(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[ToolDef],
        temperature: float,
    ) -> LLMResponse:
        if self.provider == "openrouter":
            api_key = self._require_key("OPENROUTER_API_KEY")
            url = os.getenv(
                "OPENROUTER_BASE_URL",
                "https://openrouter.ai/api/v1/chat/completions",
            ).strip()
        else:
            api_key = self._require_key("OPENAI_API_KEY")
            url = os.getenv(
                "OPENAI_BASE_URL",
                "https://api.openai.com/v1/chat/completions",
            ).strip()

        oai_messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for msg in messages:
            role = msg.get("role", "user")
            if role == "user":
                oai_messages.append({"role": "user", "content": str(msg.get("content", ""))})
            elif role == "assistant":
                entry: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
                tcs = msg.get("tool_calls") or []
                if tcs:
                    entry["tool_calls"] = [
                        {
                            "id": tc.get("id") or f"call_{secrets.token_hex(6)}",
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": json.dumps(_coerce_args(tc.get("arguments"))),
                            },
                        }
                        for tc in tcs
                    ]
                oai_messages.append(entry)
            elif role == "tool":
                oai_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(msg.get("tool_call_id") or "call_0"),
                        "name": str(msg.get("name") or "tool"),
                        "content": str(msg.get("content", "")),
                    }
                )

        payload = {
            "model": self.model_id,
            "messages": oai_messages,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ],
            "tool_choice": "auto",
            "temperature": temperature,
        }

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        if self.provider == "openrouter":
            headers["HTTP-Referer"] = os.getenv("OPENROUTER_SITE_URL", "https://aegis-ci.local")
            headers["X-Title"] = "AegisCI Autonomous SWE Engine"

        data = self._http_post_json(url, payload, headers)
        choices = data.get("choices") or []
        msg_obj = (choices[0].get("message") or {}) if choices else {}
        finish_reason = str(choices[0].get("finish_reason") or "") if choices else ""

        tool_calls: list[ToolCall] = []
        for raw_tc in msg_obj.get("tool_calls") or []:
            fn = raw_tc.get("function") or {}
            name = str(fn.get("name") or "").strip()
            if name:
                tool_calls.append(
                    ToolCall(
                        id=str(raw_tc.get("id") or f"call_{secrets.token_hex(6)}"),
                        name=name,
                        arguments=_coerce_args(fn.get("arguments")),
                    )
                )

        usage = data.get("usage") or {}
        return LLMResponse(
            text=str(msg_obj.get("content") or "").strip(),
            tool_calls=tool_calls,
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            provider=self.provider,
            model_id=str(data.get("model") or self.model_id),
            raw_finish_reason=finish_reason,
        )

    # ------------------------------------------------------------------
    # Provider 4: Anthropic (/v1/messages)
    # ------------------------------------------------------------------
    def _call_anthropic(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[ToolDef],
        temperature: float,
    ) -> LLMResponse:
        api_key = self._require_key("ANTHROPIC_API_KEY")
        url = os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1/messages").strip()

        anth_messages: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "user")
            if role == "user":
                anth_messages.append({"role": "user", "content": str(msg.get("content", ""))})
            elif role == "assistant":
                blocks: list[dict[str, Any]] = []
                if msg.get("content"):
                    blocks.append({"type": "text", "text": str(msg["content"])})
                for tc in msg.get("tool_calls") or []:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": str(tc.get("id") or f"toolu_{secrets.token_hex(6)}"),
                            "name": tc["name"],
                            "input": _coerce_args(tc.get("arguments")),
                        }
                    )
                if blocks:
                    anth_messages.append({"role": "assistant", "content": blocks})
            elif role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": str(msg.get("tool_call_id") or "toolu_0"),
                    "content": str(msg.get("content", "")),
                }
                if anth_messages and anth_messages[-1]["role"] == "user" and isinstance(
                    anth_messages[-1]["content"], list
                ):
                    anth_messages[-1]["content"].append(block)
                else:
                    anth_messages.append({"role": "user", "content": [block]})

        payload = {
            "model": self.model_id,
            "max_tokens": 4096,
            "temperature": temperature,
            "system": system_prompt,
            "messages": anth_messages,
            "tools": [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                }
                for t in tools
            ],
        }
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        data = self._http_post_json(url, payload, headers)

        text_chunks: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in data.get("content") or []:
            btype = block.get("type")
            if btype == "text" and block.get("text"):
                text_chunks.append(str(block["text"]))
            elif btype == "tool_use" and block.get("name"):
                tool_calls.append(
                    ToolCall(
                        id=str(block.get("id") or f"toolu_{secrets.token_hex(6)}"),
                        name=str(block["name"]),
                        arguments=_coerce_args(block.get("input")),
                    )
                )

        usage = data.get("usage") or {}
        return LLMResponse(
            text="\n".join(text_chunks).strip(),
            tool_calls=tool_calls,
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            provider="anthropic",
            model_id=str(data.get("model") or self.model_id),
            raw_finish_reason=str(data.get("stop_reason") or ""),
        )

    def _http_post_json(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:800]
            raise RuntimeError(
                f"{self.provider} HTTP {exc.code}: {err_body}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"{self.provider} network error: {exc.reason}") from exc

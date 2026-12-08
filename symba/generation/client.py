"""Requests to the OpenAI API with JSON replies."""

import hashlib
import json
import logging
import time
from typing import Any, Dict, Optional

import openai

from symba.generation.config import GenerationConfig

log = logging.getLogger("symba")

TEMPORARY_ERRORS = (openai.APIConnectionError, openai.RateLimitError,
                    openai.InternalServerError, ValueError)


class CallLimitError(Exception):
    """The run has sent ``max_api_calls`` requests."""


class Client:
    """Sends requests, repeats failed ones and keeps the replies.

    ``api`` is an OpenAI client; by default one is created, which reads the key
    from the environment variable ``OPENAI_API_KEY``.
    """

    def __init__(self, config: GenerationConfig, api: Any = None,
                 first_wait: float = 2.0):
        self.api = api or openai.OpenAI(timeout=config.timeout)
        self.cache_dir = config.folder / "replies"
        self.max_calls = config.max_api_calls
        self.retries = config.api_retries
        self.first_wait = first_wait
        self.calls = 0

    def ask(self, request: Dict[str, Any],
            cache_tag: Optional[str] = None) -> Dict[str, Any]:
        """Reply to a request as ``{"content", "model", "created"}``.

        With ``cache_tag`` the reply is stored, and the same request with the
        same tag returns the stored reply. Different tags give equal requests
        different replies.
        """
        path = None
        if cache_tag is not None:
            path = self.cache_dir / (_key(request, cache_tag) + ".json")
            if path.exists():
                return json.loads(path.read_text(encoding="utf-8"))
        reply = self._send(request)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(reply, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        return reply

    def _send(self, request: Dict[str, Any]) -> Dict[str, Any]:
        for attempt in range(self.retries + 1):
            if self.calls >= self.max_calls:
                raise CallLimitError(
                    f"stopped after {self.calls} requests; finished replies "
                    f"are kept, and max_api_calls sets the limit")
            self.calls += 1
            try:
                response = self.api.responses.create(**request)
                content = json.loads(response.output_text)
                if not isinstance(content, dict):
                    raise ValueError("the reply is not a JSON object")
                return {"content": content, "model": response.model,
                        "created": response.created_at}
            except TEMPORARY_ERRORS as error:
                # Old: results[item_id] = {"status": "api_error", ...}
                # rejected examples that the judge had never seen.
                if attempt == self.retries:
                    raise
                wait = self.first_wait * 2 ** min(attempt, 6)
                log.warning("%s; next try in %.0f s", type(error).__name__,
                            wait)
                time.sleep(wait)


def json_request(model: str, effort: str, system: str, user: str, name: str,
                 schema: Dict[str, Any]) -> Dict[str, Any]:
    """Arguments of ``responses.create`` for a reply that follows ``schema``."""
    return {
        "model": model,
        "reasoning": {"effort": effort},
        "input": [{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        "text": {"format": {"type": "json_schema", "name": name,
                            "schema": schema, "strict": True}},
    }


def _key(request: Dict[str, Any], tag: str) -> str:
    content = json.dumps([request, tag], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()

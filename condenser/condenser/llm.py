"""LLM client abstraction using OpenAI SDK (OpenRouter-compatible)."""

import json
import logging
import os
import time

from openai import OpenAI

from .config import CondenserConfig

logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(self, config: CondenserConfig):
        self.client = OpenAI(
            base_url=config.base_url,
            api_key=os.environ[config.api_key_env],
        )
        self.model = config.model
        self.extra_headers = {}
        if config.provider == "openrouter":
            self.extra_headers = {
                "HTTP-Referer": "https://github.com/condenser",
                "X-Title": "Knowledge Condenser",
            }

    def complete(
        self,
        system: str,
        user: str,
        temperature: float = 0.3,
        max_tokens: int = 2000,
    ) -> str:
        """Single completion with retry logic. Returns the text content."""
        last_error = None
        for attempt in range(4):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    extra_headers=self.extra_headers,
                )
                content = response.choices[0].message.content
                usage = getattr(response, "usage", None)
                if usage:
                    logger.debug(
                        "LLM usage: prompt=%s completion=%s",
                        usage.prompt_tokens,
                        usage.completion_tokens,
                    )
                return content
            except Exception as e:
                last_error = e
                if attempt < 3:
                    delay = 2 ** (attempt + 1)
                    logger.warning(
                        "LLM call failed (attempt %d/4), retrying in %ds: %s",
                        attempt + 1,
                        delay,
                        e,
                    )
                    time.sleep(delay)
        raise last_error

    def complete_json(
        self,
        system: str,
        user: str,
        temperature: float = 0.1,
        max_tokens: int = 2000,
    ) -> dict:
        """Completion with JSON parsing. System prompt must instruct JSON-only output."""
        raw = self.complete(system, user, temperature, max_tokens)
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1]
            cleaned = cleaned.rsplit("```", 1)[0]
        cleaned = cleaned.strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            logger.warning("JSON parse failed, asking LLM to fix")
            fix_response = self.complete(
                system="Fix the following malformed JSON. Return ONLY valid JSON, nothing else.",
                user=cleaned,
                temperature=0.0,
                max_tokens=max_tokens,
            )
            fixed = (
                fix_response.strip()
                .removeprefix("```json")
                .removeprefix("```")
                .removesuffix("```")
                .strip()
            )
            return json.loads(fixed)

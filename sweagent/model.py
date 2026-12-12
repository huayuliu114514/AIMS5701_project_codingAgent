"""Minimal client for the stateless OpenAI Responses API."""
from __future__ import annotations

import requests


def logged_config(config: dict) -> dict:
    """Record model settings without copying the API credential into artifacts."""
    return {name: value for name, value in config.items() if name != "api_key"}


class ContextLimitError(RuntimeError):
    """The endpoint rejected a request because the context window was exhausted."""

    def __init__(self, message: str, body: dict):
        super().__init__(message)
        self.body = body


class ResponsesModel:
    """POST one request to a stateless Responses API endpoint."""

    def __init__(self, config: dict):
        self.config = config
        if config.get("api_format", "responses") != "responses":
            raise ValueError("only the Responses API is supported")
        self.url = config["base_url"].rstrip("/") + "/responses"

    def complete(self, history: list[dict], tools: list[dict]) -> dict:
        # --- Responses API request ---
        payload = {
            "model": self.config["model"],
            "input": history,
            "tools": tools,
            "reasoning": {"effort": self.config.get("reasoning_effort", "medium")},
        }
        if "temperature" in self.config:
            payload["temperature"] = self.config["temperature"]
        if "top_p" in self.config:
            payload["top_p"] = self.config["top_p"]

        headers = {}
        key = self.config.get("api_key")
        if key:
            headers["Authorization"] = f"Bearer {key}"

        # --- HTTP request and Responses API error handling ---
        response = requests.post(
            self.url, json=payload, headers=headers, timeout=None, stream=False
        )
        try:
            body = response.json()
        except requests.exceptions.JSONDecodeError:
            response.raise_for_status()
            raise

        if not isinstance(body, dict):
            response.raise_for_status()
            raise RuntimeError("Responses API returned a non-object JSON response")
        error = body.get("error")
        if isinstance(error, dict) and error.get("code") == "context_length_exceeded":
            raise ContextLimitError(
                error.get("message", "context length exceeded"), body
            )
        response.raise_for_status()
        if error:
            raise RuntimeError(error)
        if body.get("status") == "failed":
            raise RuntimeError(error)
        return body

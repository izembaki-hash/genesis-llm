"""Optional LLM backends (Gemini, OpenAI-compatible, local HuggingFace Masked-LM).

All synthesis engines work cleanly offline using explicit LLM-authored genomes,
or dynamically query an LLM API / local HuggingFace model when configured.
"""

from __future__ import annotations

import json
import math
import os
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass
class LogitProbeResult:
    """Normalized probability distribution over candidate labels from LLM logits."""

    probabilities: dict[str, float]
    entropy: float
    top_label: str


def shannon_entropy(probs: dict[str, float]) -> float:
    """Compute normalized Shannon entropy in [0, 1] over a discrete distribution."""
    n = len(probs)
    if n <= 1:
        return 0.0
    total = sum(max(0.0, p) for p in probs.values())
    if total <= 0.0:
        return 1.0
    h = 0.0
    for p in probs.values():
        pn = max(0.0, p) / total
        if pn > 1e-12:
            h -= pn * math.log2(pn)
    return min(1.0, max(0.0, h / math.log2(n)))


class LocalMaskedLMOracle:
    """Low-RAM HuggingFace Masked-LM logit oracle (e.g., cached roberta-base)."""

    def __init__(self, model_name: str = "FacebookAI/roberta-base", allow_download: bool = False) -> None:
        self.model_name = model_name
        self.allow_download = allow_download
        self._tokenizer = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        torch.set_num_threads(min(4, os.cpu_count() or 4))
        local_only = not self.allow_download
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, local_files_only=local_only
        )
        self._model = AutoModelForMaskedLM.from_pretrained(
            self.model_name, local_files_only=local_only
        )
        self._model.eval()

    def probe_candidates(self, prompt_with_mask: str, candidates: list[str]) -> LogitProbeResult:
        """Evaluate raw softmax logits at <mask> across candidate single-token words."""
        import torch

        self._ensure_loaded()
        mask_tok = self._tokenizer.mask_token
        text = prompt_with_mask.replace("{mask}", mask_tok)
        inputs = self._tokenizer(text, return_tensors="pt")
        mask_positions = (inputs["input_ids"] == self._tokenizer.mask_token_id).nonzero(
            as_tuple=True
        )
        if len(mask_positions[1]) == 0:
            raise ValueError("Prompt must contain {mask} or model mask token.")
        mask_idx = int(mask_positions[1][0].item())

        with torch.no_grad():
            logits = self._model(**inputs).logits[0, mask_idx]

        cand_scores: dict[str, float] = {}
        for c in candidates:
            toks = self._tokenizer.encode(" " + c.strip(), add_special_tokens=False)
            if not toks:
                toks = self._tokenizer.encode(c.strip(), add_special_tokens=False)
            cand_scores[c] = float(logits[toks[0]].item())

        max_s = max(cand_scores.values())
        exps = {k: math.exp(v - max_s) for k, v in cand_scores.items()}
        z = sum(exps.values())
        probs = {k: v / z for k, v in exps.items()}
        top_label = max(probs, key=lambda k: probs[k])
        return LogitProbeResult(
            probabilities=probs,
            entropy=shannon_entropy(probs),
            top_label=top_label,
        )


class GeminiOracle:
    """Google Gemini oracle using google-genai SDK when GEMINI_API_KEY is present."""

    def __init__(self, model: str = "gemini-2.5-flash", api_key: str | None = None) -> None:
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        from google import genai

        self._client = genai.Client(api_key=key)
        self.model = model

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Request strict JSON output from Gemini."""
        from google.genai import types

        resp = self._client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                temperature=0.7,
            ),
        )
        return json.loads(resp.text)

    def probe_candidates(self, prompt: str, candidates: list[str]) -> LogitProbeResult:
        """Query candidate logprobs when supported, falling back to structured confidence."""
        from google.genai import types

        try:
            resp = self._client.models.generate_content(
                model=self.model,
                contents=(
                    f"{prompt}\nReply with ONLY one word from: {', '.join(candidates)}"
                ),
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=4,
                    response_logprobs=True,
                    logprobs=min(20, max(5, len(candidates) * 2)),
                ),
            )
            cand_map = {c.lower(): c for c in candidates}
            raw_probs: dict[str, float] = {c: 1e-4 for c in candidates}
            lp_result = resp.candidates[0].logprobs_result
            if lp_result and lp_result.top_candidates:
                for item in lp_result.top_candidates[0].candidates:
                    tok = item.token.strip().lower()
                    if tok in cand_map:
                        raw_probs[cand_map[tok]] += math.exp(item.log_probability)
            z = sum(raw_probs.values())
            probs = {k: v / z for k, v in raw_probs.items()}
            top = max(probs, key=lambda k: probs[k])
            return LogitProbeResult(probs, shannon_entropy(probs), top)
        except Exception:
            data = self.generate_json(
                "Estimate visual color probabilities strictly as JSON mapping label -> float summing to 1.",
                f"Prompt: {prompt}\nLabels: {candidates}",
            )
            probs = {c: max(1e-4, float(data.get(c, 1e-4))) for c in candidates}
            z = sum(probs.values())
            probs = {k: v / z for k, v in probs.items()}
            top = max(probs, key=lambda k: probs[k])
            return LogitProbeResult(probs, shannon_entropy(probs), top)


class OpenAICompatibleOracle:
    """Zero-dependency HTTP client for OpenAI, OpenRouter, vLLM, or local Ollama."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "llama3.1",
        api_key: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "ollama")

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.7,
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
        return json.loads(content)

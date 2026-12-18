from __future__ import annotations

from typing import Protocol, Sequence

import httpx


class Embedder(Protocol):
    def embed(self, text: str) -> list[float]: ...

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]: ...


class TextGenerator(Protocol):
    def generate_json(self, system_prompt: str, user_prompt: str) -> str: ...


class OllamaEmbeddingClient:
    """Thin sync/async client for Ollama's /api/embeddings endpoint."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        embed_model: str = "nomic-embed-text",
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.embed_model = embed_model
        self.timeout = timeout

    def _endpoint(self) -> str:
        return f"{self.base_url}/api/embeddings"

    def embed(self, text: str) -> list[float]:
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(
                self._endpoint(),
                json={"model": self.embed_model, "prompt": text},
            )
            response.raise_for_status()
            data = response.json()
        embedding = data.get("embedding")
        if not isinstance(embedding, list) or not embedding:
            raise ValueError("Ollama /api/embeddings response missing valid 'embedding' vector")
        return [float(x) for x in embedding]

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        with httpx.Client(timeout=self.timeout) as client:
            for text in texts:
                response = client.post(
                    self._endpoint(),
                    json={"model": self.embed_model, "prompt": text},
                )
                response.raise_for_status()
                data = response.json()
                embedding = data.get("embedding")
                if not isinstance(embedding, list) or not embedding:
                    raise ValueError(
                        "Ollama /api/embeddings response missing valid 'embedding' vector"
                    )
                vectors.append([float(x) for x in embedding])
        return vectors

    async def aembed(self, text: str) -> list[float]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                self._endpoint(),
                json={"model": self.embed_model, "prompt": text},
            )
            response.raise_for_status()
            data = response.json()
        embedding = data.get("embedding")
        if not isinstance(embedding, list) or not embedding:
            raise ValueError("Ollama /api/embeddings response missing valid 'embedding' vector")
        return [float(x) for x in embedding]

    async def aembed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for text in texts:
                response = await client.post(
                    self._endpoint(),
                    json={"model": self.embed_model, "prompt": text},
                )
                response.raise_for_status()
                data = response.json()
                embedding = data.get("embedding")
                if not isinstance(embedding, list) or not embedding:
                    raise ValueError(
                        "Ollama /api/embeddings response missing valid 'embedding' vector"
                    )
                vectors.append([float(x) for x in embedding])
        return vectors


class OllamaGenerationClient:
    """Thin sync/async client for Ollama's /api/chat endpoint in strict JSON mode."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        llm_model: str = "llama3.2:3b",
        timeout: float = 60.0,
        temperature: float = 0.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.llm_model = llm_model
        self.timeout = timeout
        self.temperature = temperature

    def _endpoint(self) -> str:
        return f"{self.base_url}/api/chat"

    def _build_payload(self, system_prompt: str, user_prompt: str) -> dict[str, object]:
        return {
            "model": self.llm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "format": "json",
            "stream": False,
            "options": {"temperature": self.temperature},
        }

    @staticmethod
    def _extract_content(data: dict[str, object]) -> str:
        message = data.get("message")
        if not isinstance(message, dict):
            raise ValueError("Ollama /api/chat response missing 'message' object")
        content = message.get("content")
        if not isinstance(content, str):
            raise ValueError("Ollama /api/chat response missing string 'message.content'")
        return content

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(
                self._endpoint(),
                json=self._build_payload(system_prompt, user_prompt),
            )
            response.raise_for_status()
            data = response.json()
        return self._extract_content(data)

    async def agenerate_json(self, system_prompt: str, user_prompt: str) -> str:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                self._endpoint(),
                json=self._build_payload(system_prompt, user_prompt),
            )
            response.raise_for_status()
            data = response.json()
        return self._extract_content(data)

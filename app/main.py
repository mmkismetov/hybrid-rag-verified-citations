from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException
from qdrant_client import QdrantClient

from app.clients.ollama import OllamaEmbeddingClient, OllamaGenerationClient
from app.config import get_settings
from app.ingestion.store import DocumentStore
from app.schemas import HealthResponse, IngestRequest, IngestResponse, QueryRequest, QueryResponse
from app.services.rag_service import RAGService


def _build_default_rag_service() -> RAGService:
    settings = get_settings()
    store = DocumentStore(settings.sqlite_path)
    embedder = OllamaEmbeddingClient(
        base_url=settings.ollama_url,
        embed_model=settings.embed_model,
    )
    generator = OllamaGenerationClient(
        base_url=settings.ollama_url,
        llm_model=settings.llm_model,
    )
    qdrant = QdrantClient(url=settings.qdrant_url)
    return RAGService(
        store=store,
        embedder=embedder,
        generator=generator,
        qdrant=qdrant,
        collection_name=settings.collection_name,
    )


def _parse_user_roles_header(header_value: str | None) -> list[str]:
    if header_value is None:
        return ["employee"]
    return [part.strip() for part in header_value.split(",") if part.strip()]


def create_app(rag_service: RAGService | None = None) -> FastAPI:
    state: dict[str, RAGService | None] = {"service": rag_service}
    owns_service = rag_service is None

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if state["service"] is None:
            state["service"] = _build_default_rag_service()
        try:
            yield
        finally:
            if owns_service and state["service"] is not None:
                state["service"].close()
                state["service"] = None

    application = FastAPI(
        title="Hybrid RAG with Verified Citations",
        version="0.1.0",
        lifespan=lifespan,
    )

    def get_rag_service() -> RAGService:
        if state["service"] is None:
            state["service"] = _build_default_rag_service()
        return state["service"]

    @application.get("/health", response_model=HealthResponse)
    def health(service: RAGService = Depends(get_rag_service)) -> HealthResponse:
        result = service.check_health()
        if result.status != "ok":
            raise HTTPException(status_code=503, detail=result.model_dump())
        return result

    @application.post("/ingest", response_model=IngestResponse)
    def ingest(
        request: IngestRequest | None = None,
        service: RAGService = Depends(get_rag_service),
    ) -> IngestResponse:
        manifest_path = request.manifest_path if request is not None else None
        return service.ingest(manifest_path=manifest_path)

    @application.post("/query", response_model=QueryResponse)
    def query(
        request: QueryRequest,
        x_user_roles: str | None = Header(default=None, alias="X-User-Roles"),
        service: RAGService = Depends(get_rag_service),
    ) -> QueryResponse:
        roles = _parse_user_roles_header(x_user_roles)
        return service.query(
            query=request.query,
            user_roles=roles,
            top_k=request.top_k,
        )

    return application


app = create_app()

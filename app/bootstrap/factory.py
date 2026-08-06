from __future__ import annotations

from app.application.prescriptive_service import (
    PrescriptiveService,
)
from app.llm.llm_service import LLMService
from app.llm.providers import (
    LLMProvider,
    create_llm_provider,
)
from app.rag.chunker import (
    DocumentChunk,
    DocumentChunker,
)
from app.rag.document_router import (
    DocumentRouter,
)
from app.rag.embeddings import (
    EmbeddingService,
)
from app.rag.generator import (
    PromptGenerator,
)
from app.rag.loader import (
    DocumentLoader,
)
from app.rag.retriever import (
    DocumentRetriever,
)
from app.rag.vector_store import (
    InMemoryVectorStore,
)


class FactoryMindApplication:
    """
    Constrói e inicializa todos os componentes
    necessários para executar o FactoryMind AI.

    A Factory centraliza a criação dos serviços
    e evita repetição de código na API,
    no dashboard e nos scripts de teste.
    """

    DEFAULT_FAULTS_TO_INDEX = (
        "rolamento_inner",
        "desalinhamento",
        "desbalanceamento",
        "correia",
        "polia",
        "cocked_rotor",
    )

    def __init__(
        self,
        llm_provider: LLMProvider | None = None,
        faults_to_index: tuple[str, ...] | None = None,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        minimum_chunk_size: int = 100,
        temperature: float = 0.1,
        max_tokens: int = 800,
    ) -> None:
        """
        Inicializa toda a aplicação.

        llm_provider:
            permite informar manualmente Mock,
            OpenAI ou futuramente Ollama.

        faults_to_index:
            define quais condições serão usadas
            para construir a base documental.
        """

        self.faults_to_index = (
            faults_to_index
            or self.DEFAULT_FAULTS_TO_INDEX
        )

        self.router = DocumentRouter()

        self.loader = DocumentLoader()

        self.chunker = DocumentChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            minimum_chunk_size=minimum_chunk_size,
        )

        self.embedding_service = EmbeddingService()

        self.vector_store = InMemoryVectorStore()

        self.prompt_generator = PromptGenerator()

        resolved_provider = (
            llm_provider
            or create_llm_provider()
        )

        self.llm_service = LLMService(
            provider=resolved_provider,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        self.indexed_chunks: tuple[
            DocumentChunk,
            ...
        ] = ()

        self._build_vector_store()

        self.retriever = DocumentRetriever(
            router=self.router,
            embedding_service=self.embedding_service,
            vector_store=self.vector_store,
        )

        self.prescriptive_service = (
            PrescriptiveService(
                retriever=self.retriever,
                prompt_generator=self.prompt_generator,
                llm_service=self.llm_service,
            )
        )

    def _build_vector_store(
        self,
    ) -> None:
        """
        Carrega os documentos cadastrados,
        cria os chunks, gera embeddings
        e constrói o índice vetorial.
        """

        chunks: list[DocumentChunk] = []

        known_chunk_ids: set[str] = set()

        for fault in self.faults_to_index:
            routing_result = self.router.route(
                fault
            )

            if not routing_result.has_documentation:
                continue

            loaded_documents = self.loader.load_many(
                routing_result.documents
            )

            generated_chunks = (
                self.chunker.chunk_many(
                    loaded_documents
                )
            )

            for chunk in generated_chunks:
                if chunk.chunk_id in known_chunk_ids:
                    continue

                chunks.append(
                    chunk
                )

                known_chunk_ids.add(
                    chunk.chunk_id
                )

        if not chunks:
            raise RuntimeError(
                "Nenhum chunk documental foi gerado. "
                "Verifique o catálogo e os arquivos "
                "em data/documents."
            )

        self.indexed_chunks = tuple(
            chunks
        )

        embedding_result = (
            self.embedding_service.encode_chunks(
                self.indexed_chunks
            )
        )

        self.vector_store.build(
            embedding_result
        )

    def statistics(
        self,
    ) -> dict:
        """
        Retorna informações gerais
        da aplicação inicializada.
        """

        vector_statistics = (
            self.vector_store.statistics()
        )

        return {
            "indexed_faults": list(
                self.faults_to_index
            ),
            "total_chunks": len(
                self.indexed_chunks
            ),
            "total_vectors": (
                vector_statistics[
                    "total_vectors"
                ]
            ),
            "vector_dimension": (
                vector_statistics[
                    "vector_dimension"
                ]
            ),
            "total_documents": (
                vector_statistics[
                    "total_documents"
                ]
            ),
            "document_ids": (
                vector_statistics[
                    "document_ids"
                ]
            ),
            "llm_provider": (
                self.llm_service
                .provider
                .provider_name
            ),
            "llm_model": (
                self.llm_service
                .provider
                .model_name
            ),
        }
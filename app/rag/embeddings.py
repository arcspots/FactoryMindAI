from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer

from app.rag.chunker import DocumentChunk


@dataclass(frozen=True)
class EmbeddedChunk:
    """
    Representa um chunk e seu vetor numérico.

    Embedding = representação matemática
    do significado de um texto.
    """

    chunk: DocumentChunk
    vector: np.ndarray


@dataclass(frozen=True)
class EmbeddingResult:
    """
    Resultado da vetorização dos chunks.
    """

    embedded_chunks: tuple[EmbeddedChunk, ...]
    vectors: np.ndarray
    vector_dimension: int
    model_name: str


class EmbeddingService:
    """
    Transforma textos em vetores semânticos.

    Textos semanticamente parecidos tendem
    a produzir vetores próximos.
    """

    DEFAULT_MODEL_NAME = (
        "sentence-transformers/"
        "paraphrase-multilingual-MiniLM-L12-v2"
    )

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        batch_size: int = 32,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(
                "batch_size deve ser maior que zero."
            )

        self.model_name = model_name
        self.batch_size = batch_size

        self.model = SentenceTransformer(
            self.model_name
        )

    def encode_chunks(
        self,
        chunks: tuple[DocumentChunk, ...],
    ) -> EmbeddingResult:
        """
        Gera embeddings para todos os chunks.
        """

        if not chunks:
            raise ValueError(
                "Nenhum chunk foi informado."
            )

        texts = [
            chunk.text
            for chunk in chunks
        ]

        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        numeric_vectors = np.asarray(
            vectors,
            dtype=np.float32,
        )

        embedded_chunks = tuple(
            EmbeddedChunk(
                chunk=chunk,
                vector=numeric_vectors[index],
            )
            for index, chunk in enumerate(chunks)
        )

        return EmbeddingResult(
            embedded_chunks=embedded_chunks,
            vectors=numeric_vectors,
            vector_dimension=int(
                numeric_vectors.shape[1]
            ),
            model_name=self.model_name,
        )

    def encode_query(
        self,
        query: str,
    ) -> np.ndarray:
        """
        Gera o embedding de uma pergunta.

        Query = pergunta ou texto pesquisado.
        """

        cleaned_query = str(query).strip()

        if not cleaned_query:
            raise ValueError(
                "A pergunta não pode estar vazia."
            )

        vector = self.model.encode(
            cleaned_query,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return np.asarray(
            vector,
            dtype=np.float32,
        )

    @staticmethod
    def cosine_similarity(
        vector_a: np.ndarray,
        vector_b: np.ndarray,
    ) -> float:
        """
        Calcula a similaridade de cosseno.

        Como os vetores são normalizados,
        o produto escalar representa
        diretamente sua similaridade.
        """

        first_vector = np.asarray(
            vector_a,
            dtype=np.float32,
        )

        second_vector = np.asarray(
            vector_b,
            dtype=np.float32,
        )

        if first_vector.shape != second_vector.shape:
            raise ValueError(
                "Os vetores possuem dimensões diferentes."
            )

        similarity = np.dot(
            first_vector,
            second_vector,
        )

        return float(similarity)
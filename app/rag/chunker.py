from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.rag.loader import LoadedDocument, LoadedPage


@dataclass(frozen=True)
class DocumentChunk:
    """
    Representa um trecho de um documento técnico.

    chunk_index:
        posição do trecho dentro do documento.

    start_character / end_character:
        posição aproximada do trecho no texto da página.
    """

    chunk_id: str
    document_id: str
    document_title: str
    source_path: Path
    page_number: int
    chunk_index: int
    text: str
    start_character: int
    end_character: int
    character_count: int


class DocumentChunker:
    """
    Divide documentos em trechos menores.

    Chunking = separar textos grandes em blocos.
    Overlap = repetir parte do trecho anterior
    para preservar o contexto.
    """

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        minimum_chunk_size: int = 100,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError(
                "chunk_size deve ser maior que zero."
            )

        if chunk_overlap < 0:
            raise ValueError(
                "chunk_overlap não pode ser negativo."
            )

        if chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap deve ser menor que chunk_size."
            )

        if minimum_chunk_size <= 0:
            raise ValueError(
                "minimum_chunk_size deve ser maior que zero."
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.minimum_chunk_size = minimum_chunk_size

    def chunk_document(
        self,
        document: LoadedDocument,
    ) -> tuple[DocumentChunk, ...]:
        """
        Divide todas as páginas de um documento.
        """

        chunks: list[DocumentChunk] = []
        chunk_index = 0

        for page in document.pages:
            page_chunks = self._chunk_page(
                page=page,
                initial_chunk_index=chunk_index,
            )

            chunks.extend(page_chunks)
            chunk_index += len(page_chunks)

        return tuple(chunks)

    def chunk_many(
        self,
        documents: tuple[LoadedDocument, ...],
    ) -> tuple[DocumentChunk, ...]:
        """
        Divide vários documentos.
        """

        chunks: list[DocumentChunk] = []

        for document in documents:
            chunks.extend(
                self.chunk_document(document)
            )

        return tuple(chunks)

    def _chunk_page(
        self,
        page: LoadedPage,
        initial_chunk_index: int,
    ) -> list[DocumentChunk]:
        """
        Divide o texto de uma única página.
        """

        text = page.text.strip()

        if not text:
            return []

        chunks: list[DocumentChunk] = []

        start = 0
        chunk_index = initial_chunk_index

        while start < len(text):
            raw_end = min(
                start + self.chunk_size,
                len(text),
            )

            end = self._find_natural_break(
                text=text,
                start=start,
                proposed_end=raw_end,
            )

            chunk_text = text[start:end].strip()

            if (
                len(chunk_text) >= self.minimum_chunk_size
                or end == len(text)
            ):
                chunk_id = (
                    f"{page.document_id}"
                    f"_p{page.page_number}"
                    f"_c{chunk_index}"
                )

                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        document_id=page.document_id,
                        document_title=page.document_title,
                        source_path=page.source_path,
                        page_number=page.page_number,
                        chunk_index=chunk_index,
                        text=chunk_text,
                        start_character=start,
                        end_character=end,
                        character_count=len(chunk_text),
                    )
                )

                chunk_index += 1

            if end >= len(text):
                break

            start = max(
                end - self.chunk_overlap,
                start + 1,
            )

        return chunks

    @staticmethod
    def _find_natural_break(
        text: str,
        start: int,
        proposed_end: int,
    ) -> int:
        """
        Tenta terminar o chunk em um ponto natural.

        Prioridade:
        1. quebra de linha;
        2. final de frase;
        3. espaço;
        4. limite bruto.
        """

        if proposed_end >= len(text):
            return len(text)

        search_start = max(
            start,
            proposed_end - 200,
        )

        window = text[
            search_start:proposed_end
        ]

        break_candidates = [
            window.rfind("\n"),
            window.rfind(". "),
            window.rfind("; "),
            window.rfind(": "),
            window.rfind(" "),
        ]

        best_break = max(
            break_candidates
        )

        if best_break == -1:
            return proposed_end

        return search_start + best_break + 1
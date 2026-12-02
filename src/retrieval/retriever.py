"""Retrieve relevant source chunks with BM25."""

from rank_bm25 import BM25Okapi

from src.retrieval.storage import Storage
from src.retrieval.tokenizer import tokenize
from src.schemas import MinimalSource, SourceChunk


class Retriever:
    """Search a stored BM25 index."""

    def __init__(self, index_path: str) -> None:
        """Load the stored chunks and BM25 index."""
        self.chunks: list[SourceChunk] = []
        self.bm25: BM25Okapi | None = None
        self._chunks_by_location: (
            dict[tuple[str, int, int], SourceChunk] | None
        ) = None

        data = Storage().load(index_path)
        if data is not None:
            self.chunks, self.bm25 = data

    def _location_map(self) -> dict[tuple[str, int, int], SourceChunk]:
        """Build the location lookup map on first use."""
        if self._chunks_by_location is None:
            self._chunks_by_location = {
                (
                    chunk.file_path,
                    chunk.first_character_index,
                    chunk.last_character_index,
                ): chunk
                for chunk in self.chunks
            }
        return self._chunks_by_location

    def get_chunks(self, sources: list[MinimalSource]) -> list[SourceChunk]:
        """Return complete chunks for saved source locations."""
        lookup = self._location_map()
        chunks: list[SourceChunk] = []
        for source in sources:
            key = (
                source.file_path,
                source.first_character_index,
                source.last_character_index,
            )
            chunk = lookup.get(key)
            if chunk is not None:
                chunks.append(chunk)
        return chunks

    def search_chunks(self, query: str, k: int) -> list[SourceChunk]:
        """Return the top-k complete source chunks for a query."""
        if not query.strip() or k < 1 or self.bm25 is None:
            return []

        tokens = tokenize(query)
        if not tokens:
            return []

        results: list[SourceChunk] = self.bm25.get_top_n(
            tokens,
            self.chunks,
            n=k,
        )
        return results

    def search(self, query: str, k: int) -> list[MinimalSource]:
        """Return the top-k source locations for a query."""
        return [
            MinimalSource(
                file_path=chunk.file_path,
                first_character_index=chunk.first_character_index,
                last_character_index=chunk.last_character_index,
            )
            for chunk in self.search_chunks(query, k)
        ]

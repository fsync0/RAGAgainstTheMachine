"""Split source files into searchable chunks."""

from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from src.schemas import SourceChunk, SourceFile

MAX_CHUNK_SIZE = 2000


class Chunker:
    """Split Python and text files with language-aware rules."""

    def _build_splitter(
        self,
        language: Language,
        max_chunk_size: int,
    ) -> RecursiveCharacterTextSplitter:
        """Create a splitter for one language."""
        return RecursiveCharacterTextSplitter.from_language(
            language=language,
            chunk_size=min(max_chunk_size, MAX_CHUNK_SIZE),
            chunk_overlap=0,
            keep_separator=True,
            add_start_index=True,
            strip_whitespace=False,
        )

    def _chunk_file(
        self,
        source_file: SourceFile,
        splitter: RecursiveCharacterTextSplitter,
    ) -> list[SourceChunk]:
        """Split one file and keep its character indexes."""
        if not source_file.text:
            return []

        chunks: list[SourceChunk] = []
        for part in splitter.create_documents([source_file.text]):
            start = int(part.metadata["start_index"])
            end = start + len(part.page_content)
            if source_file.text[start:end] != part.page_content:
                continue
            chunks.append(
                SourceChunk(
                    file_path=source_file.file_path,
                    text=part.page_content,
                    first_character_index=start,
                    last_character_index=end,
                )
            )
        return chunks

    def chunk(
        self,
        source_files: list[SourceFile],
        max_chunk_size: int,
    ) -> list[SourceChunk]:
        """Split every source file into chunks."""
        if max_chunk_size < 1:
            return []

        splitters = {
            Language.PYTHON: self._build_splitter(
                Language.PYTHON,
                max_chunk_size,
            ),
            Language.MARKDOWN: self._build_splitter(
                Language.MARKDOWN,
                max_chunk_size,
            ),
        }

        chunks: list[SourceChunk] = []
        for source_file in source_files:
            language = (
                Language.PYTHON
                if source_file.file_path.endswith(".py")
                else Language.MARKDOWN
            )
            chunks.extend(self._chunk_file(source_file, splitters[language]))
        return chunks

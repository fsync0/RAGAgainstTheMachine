"""Command-line interface for the RAG application."""

from pathlib import Path
import sys

import fire
from pydantic import BaseModel
from tqdm import tqdm

from src.dataset_io import load_dataset, load_json, save_json
from src.evaluation import evaluate_results
from src.generation.generator import Generator
from src.indexer import Indexer
from src.retrieval.retriever import Retriever
from src.schemas import (
    MinimalAnswer,
    MinimalSearchResults,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)


class RagCli:
    """Commands for indexing, searching, and answering questions."""

    @staticmethod
    def _positive_int(value: object) -> int | None:
        """Convert a CLI value to a positive integer when possible."""
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value if value > 0 else None
        if isinstance(value, str):
            try:
                number = int(value)
            except ValueError:
                return None
            return number if number > 0 else None
        return None

    @staticmethod
    def _path_error(**paths: object) -> str | None:
        """Return an error for the first invalid CLI path."""
        for name, value in paths.items():
            if not isinstance(value, str) or not value.strip():
                label = "save directory" if name == "save_directory" else name
                return f"{label} must be a non-empty path string."
        return None

    @staticmethod
    def _clean_query(query: object) -> str:
        """Normalize a CLI query value to a string."""
        return "" if query is None else str(query)

    @staticmethod
    def _load_retriever(index_path: str) -> Retriever | None:
        """Load the search index or return None if unavailable."""
        retriever = Retriever(index_path)
        return retriever if retriever.bm25 is not None else None

    @staticmethod
    def _save_batch(
        results: BaseModel,
        input_path: str,
        save_directory: str,
    ) -> Path | None:
        """Save batch results using the input file's name."""
        filename = Path(input_path).name
        output_path = Path(save_directory).joinpath(filename)
        if save_json(results, str(output_path)):
            return output_path
        return None

    def index(
        self,
        max_chunk_size: int = 2000,
        raw_path: str = "data/raw",
        output_path: str = "data/processed",
    ) -> str:
        """Build an index from source files."""
        path_error = self._path_error(
            raw_path=raw_path, output_path=output_path
        )
        if path_error is not None:
            return path_error

        chunk_size = self._positive_int(max_chunk_size)
        if chunk_size is None:
            return "max_chunk_size must be a positive integer."

        warning = ""
        if chunk_size > 2000:
            warning = (
                f"Warning: max_chunk_size {chunk_size} exceeds 2000; "
                "using 2000.\n"
            )
            chunk_size = 2000

        count = Indexer().index(raw_path, output_path, chunk_size)
        if count == 0:
            return "Indexing failed or no supported files were found."
        return (
            f"{warning}Ingestion complete! "
            f"Indexed {count} chunks under {output_path}/"
        )

    def search(
        self,
        query: str,
        k: int = 5,
        output_path: str = "data/processed",
    ) -> str:
        """Return the top-k sources for a query."""
        path_error = self._path_error(output_path=output_path)
        if path_error is not None:
            return path_error

        result_count = self._positive_int(k)
        if result_count is None:
            return "k must be a positive integer."

        retriever = self._load_retriever(output_path)
        if retriever is None:
            return "Could not load the index."

        sources = retriever.search(self._clean_query(query), result_count)
        if not sources:
            return "No sources found."
        return "\n".join(
            (
                f"{source.file_path} "
                f"[{source.first_character_index}:"
                f"{source.last_character_index}]"
            )
            for source in sources
        )

    def search_dataset(
        self,
        dataset_path: str,
        k: int = 5,
        save_directory: str = "data/output/search_results",
        index_path: str = "data/processed",
    ) -> str:
        """Search every question in a dataset."""
        path_error = self._path_error(
            dataset_path=dataset_path,
            save_directory=save_directory,
            index_path=index_path,
        )
        if path_error is not None:
            return path_error

        result_count = self._positive_int(k)
        if result_count is None:
            return "k must be a positive integer."

        dataset = load_dataset(dataset_path)
        if dataset is None:
            return "Could not load the dataset."

        retriever = self._load_retriever(index_path)
        if retriever is None:
            return "Could not load the index."
        search_results = [
            MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=retriever.search(
                    question.question,
                    result_count,
                ),
            )
            for question in tqdm(
                dataset.rag_questions,
                desc="Searching",
                unit="question",
            )
        ]

        results = StudentSearchResults(
            search_results=search_results,
            k=result_count,
        )
        output_path = self._save_batch(results, dataset_path, save_directory)
        if output_path is None:
            return "Could not save the search results."
        return f"Saved student_search_results to {output_path}"

    def answer(
        self,
        query: str,
        k: int = 5,
        index_path: str = "data/processed",
        max_new_tokens: int = 256,
    ) -> str:
        """Generate an answer from retrieved source chunks."""
        path_error = self._path_error(index_path=index_path)
        if path_error is not None:
            return path_error

        result_count = self._positive_int(k)
        if result_count is None:
            return "k must be a positive integer."

        token_count = self._positive_int(max_new_tokens)
        if token_count is None:
            return "max_new_tokens must be a positive integer."

        retriever = self._load_retriever(index_path)
        if retriever is None:
            return "Could not load the index."

        clean_query = self._clean_query(query)
        chunks = retriever.search_chunks(clean_query, result_count)
        return Generator().answer(clean_query, chunks, token_count)

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = "data/output/search_results_and_answer",
        index_path: str = "data/processed",
        max_new_tokens: int = 256,
    ) -> str:
        """Generate answers for every search result in a dataset."""
        path_error = self._path_error(
            student_search_results_path=student_search_results_path,
            save_directory=save_directory,
            index_path=index_path,
        )
        if path_error is not None:
            return path_error

        token_count = self._positive_int(max_new_tokens)
        if token_count is None:
            return "max_new_tokens must be a positive integer."

        student_results = load_json(
            student_search_results_path,
            StudentSearchResults,
        )
        if student_results is None:
            return "Could not load the search results."

        retriever = self._load_retriever(index_path)
        if retriever is None:
            return "Could not load the index."

        generator = Generator()
        answers = [
            MinimalAnswer(
                question_id=result.question_id,
                question=result.question,
                retrieved_sources=result.retrieved_sources,
                answer=generator.answer(
                    result.question,
                    retriever.get_chunks(result.retrieved_sources),
                    token_count,
                ),
            )
            for result in tqdm(
                student_results.search_results,
                desc="Answering",
                unit="question",
            )
        ]

        results = StudentSearchResultsAndAnswer(
            search_results=answers,
            k=student_results.k,
        )
        output_path = self._save_batch(
            results, student_search_results_path, save_directory
        )
        if output_path is None:
            return "Could not save the answers."
        return f"Saved student_search_results_and_answer to {output_path}"

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
    ) -> str:
        """Report recall scores for student search results."""
        path_error = self._path_error(
            student_search_results_path=student_search_results_path,
            dataset_path=dataset_path,
        )
        if path_error is not None:
            return path_error

        scores = evaluate_results(student_search_results_path, dataset_path)
        if scores is None:
            return "Could not load the evaluation files."
        return "\n".join(
            f"Recall@{k}: {score:.3f} ({score:.1%})"
            for k, score in scores.items()
        )


def main() -> None:
    """Start the command-line interface."""
    try:
        fire.Fire(RagCli)
    except KeyboardInterrupt:
        print(
            "KeyboardInterrupt: operation cancelled by user.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    except OSError as error:
        print(f"Error: {type(error).__name__}", file=sys.stderr)
        raise SystemExit(1)

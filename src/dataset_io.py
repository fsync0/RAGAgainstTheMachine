"""Read and write RAG JSON files."""

from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from src.schemas import RagDataset

ModelT = TypeVar("ModelT", bound=BaseModel)


def load_json(file_path: str, model: type[ModelT]) -> ModelT | None:
    """Load and validate a JSON file into a Pydantic model."""
    try:
        return model.model_validate_json(Path(file_path).read_bytes())
    except (OSError, TypeError, ValidationError):
        return None


def load_dataset(dataset_path: str) -> RagDataset | None:
    """Load and validate a RAG dataset JSON file."""
    return load_json(dataset_path, RagDataset)


def save_json(data: BaseModel, output_path: str) -> bool:
    """Save a Pydantic model as a JSON file."""
    try:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data.model_dump_json(indent=2), encoding="utf-8")
    except (OSError, TypeError, ValueError):
        return False
    return True

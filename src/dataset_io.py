"""Read and write RAG JSON files."""

import json
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from src.schemas import RagDataset

ModelT = TypeVar("ModelT", bound=BaseModel)


def load_json(file_path: str, model: type[ModelT]) -> ModelT | None:
    """Load and validate a JSON file into a Pydantic model."""
    try:
        with Path(file_path).open("r", encoding="utf-8") as file:
            data = json.load(file)
        return model.model_validate(data)
    except (
        OSError,
        TypeError,
        UnicodeDecodeError,
        ValidationError,
        json.JSONDecodeError,
    ):
        return None


def load_dataset(dataset_path: str) -> RagDataset | None:
    """Load and validate a RAG dataset JSON file."""
    return load_json(dataset_path, RagDataset)


def save_json(data: BaseModel, output_path: str) -> bool:
    """Save a Pydantic model as a JSON file."""
    try:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            file.write(data.model_dump_json(indent=2))
    except (OSError, TypeError, ValueError):
        return False
    return True

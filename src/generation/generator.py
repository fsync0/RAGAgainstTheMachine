"""Generate grounded answers with a local Qwen model."""

from typing import Any

from src.generation.prompts import build_prompt
from src.schemas import SourceChunk

MODEL_NAME = "Qwen/Qwen3-0.6B"
MAX_INPUT_TOKENS = 4096


class Generator:
    """Load Qwen and generate answers from retrieved sources."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        """Store the model name. The model is loaded later."""
        self.model_name = model_name
        self._pipe: Any = None

    def load_model(self) -> Any:
        """Load the model once. Return None if loading fails."""
        if self._pipe is None:
            try:
                from transformers import pipeline

                self._pipe = pipeline("text-generation", model=self.model_name)
            except Exception:
                return None
        return self._pipe

    def _format_prompt(
        self,
        tokenizer: Any,
        question: str,
        sources: list[SourceChunk],
    ) -> str:
        """Build the prompt. Drop the last sources if it is too long."""
        kept = list(sources)
        while True:
            content = build_prompt(question, kept)
            prompt = str(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
            if (
                len(kept) <= 1
                or len(tokenizer.encode(prompt)) <= MAX_INPUT_TOKENS
            ):
                return prompt
            kept.pop()

    def answer(
        self,
        question: str,
        sources: list[SourceChunk],
        max_new_tokens: int = 256,
    ) -> str:
        """Answer the question using the retrieved sources."""
        if not question.strip():
            return "Please provide a question."
        if not sources:
            return "I could not answer because no sources were retrieved."
        if max_new_tokens < 1:
            return "max_new_tokens must be a positive integer."

        pipe = self.load_model()
        if pipe is None:
            return "The local model could not be loaded."

        try:
            outputs = pipe(
                self._format_prompt(pipe.tokenizer, question, sources),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                return_full_text=False,
            )
            return str(outputs[0]["generated_text"]).strip()
        except Exception:
            return "The local model could not generate an answer."

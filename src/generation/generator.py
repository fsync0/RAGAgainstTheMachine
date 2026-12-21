"""Generate grounded answers with a local Qwen model."""

from typing import Any

from src.generation.prompts import build_prompt
from src.schemas import SourceChunk

MODEL_NAME = "Qwen/Qwen3-0.6B"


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
        input_budget: int,
    ) -> str | None:
        """Build a prompt with at least one source within the token budget."""
        for count in range(len(sources), 0, -1):
            content = build_prompt(question, sources[:count])
            prompt = str(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
            tokens = tokenizer.encode(prompt, add_special_tokens=False)
            if len(tokens) <= input_budget:
                return prompt
        return None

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
            context_limit = min(
                pipe.model.config.max_position_embeddings,
                pipe.tokenizer.model_max_length,
            )
            input_budget = context_limit - max_new_tokens
            if input_budget < 1:
                return "max_new_tokens must be below the model context limit."

            prompt = self._format_prompt(
                pipe.tokenizer, question, sources, input_budget
            )
            if prompt is None:
                return "The question and a source do not fit in the context."

            outputs = pipe(
                prompt,
                max_new_tokens=max_new_tokens,
                add_special_tokens=False,
                do_sample=False,
                return_full_text=False,
            )
            return str(outputs[0]["generated_text"]).strip()
        except Exception:
            return "The local model could not generate an answer."

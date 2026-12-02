"""Generate grounded answers with a local Qwen model."""

from typing import Any

from src.generation.prompts import build_prompt
from src.schemas import SourceChunk

MODEL_NAME = "Qwen/Qwen3-0.6B"
MAX_INPUT_TOKENS = 4096


class Generator:
    """Load Qwen and generate answers from retrieved sources."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        """Store the model name without loading model weights yet."""
        self.model_name = model_name
        self._loaded: tuple[Any, Any, Any] | None = None
        self.device = "cpu"

    def load_model(self) -> tuple[Any, Any, Any] | None:
        """Load the tokenizer, model weights, and torch module once."""
        if self._loaded is not None:
            return self._loaded

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            tokenizer: Any = AutoTokenizer.from_pretrained(self.model_name)
            model: Any = AutoModelForCausalLM.from_pretrained(self.model_name)
            model.to(self.device)
            model.eval()
            self._loaded = (tokenizer, model, torch)
        except Exception:
            self._loaded = None
            return None
        return self._loaded

    def _format_prompt(
        self,
        tokenizer: Any,
        question: str,
        sources: list[SourceChunk],
    ) -> str:
        """Format prompt while fitting sources within the token budget."""
        kept = list(sources)
        while True:
            prompt = build_prompt(question, kept)
            messages = [{"role": "user", "content": prompt}]
            text = str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
            token_count = len(tokenizer.encode(text))
            if token_count <= MAX_INPUT_TOKENS or len(kept) <= 1:
                return text
            kept.pop()

    def answer(
        self,
        question: str,
        sources: list[SourceChunk],
        max_new_tokens: int = 256,
    ) -> str:
        """Generate an answer grounded in retrieved source chunks."""
        if not question.strip():
            return "Please provide a question."
        if not sources:
            return "I could not answer because no sources were retrieved."
        if max_new_tokens < 1:
            return "max_new_tokens must be a positive integer."

        loaded = self.load_model()
        if loaded is None:
            return "The local model could not be loaded."
        tokenizer, model, torch = loaded

        try:
            text = self._format_prompt(tokenizer, question, sources)
            inputs = tokenizer(text, return_tensors="pt").to(self.device)
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            answer_tokens = output[0][inputs.input_ids.shape[1]:]
            generated = tokenizer.decode(
                answer_tokens,
                skip_special_tokens=True,
            )
            return str(generated).strip()
        except Exception:
            return "The local model could not generate an answer."

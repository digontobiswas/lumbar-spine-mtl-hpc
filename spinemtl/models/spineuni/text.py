"""Task / prompt encoder: frozen T5-small encoder from a LOCAL cache, or learned per-task embeddings (fallback)."""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from ...utils import get_logger

TASK_PROMPTS = [
    "segment the intervertebral discs, vertebrae and spinal canal",   # 0 segment
    "detect every disc and vertebra",                                  # 1 detect
    "grade the degeneration of every intervertebral disc",             # 2 grade
    "write a structured report of the lumbar spine",                   # 3 report
]
TASK_SEG, TASK_DET, TASK_GRADE, TASK_REPORT = range(4)
T5_DIM = 512


class TaskTextEncoder(nn.Module):
    """Per-task text tokens (T x D) and a task embedding (D).

    `encoder: t5`: the T5 encoder states of the four prompts are computed ONCE (local_files_only, never
    downloads) and stored as buffers (so checkpoints are self-contained); only a Linear projection is trained.
    If the cache / transformers is missing, or `encoder: learned`, learned tokens are used instead.
    """

    def __init__(self, dim: int, encoder: str = "learned", cache_dir: str = "data/hf_cache",
                 model_name: str = "t5-small", n_learned_tokens: int = 4, max_tokens: int = 16):
        super().__init__()
        self.learned = nn.Parameter(torch.randn(len(TASK_PROMPTS), n_learned_tokens, dim) * 0.02)
        self.register_buffer("t5_states", torch.zeros(len(TASK_PROMPTS), max_tokens, T5_DIM))
        self.register_buffer("t5_mask", torch.zeros(len(TASK_PROMPTS), max_tokens, dtype=torch.bool))
        self.register_buffer("t5_ready", torch.zeros((), dtype=torch.bool))
        self.t5_proj = nn.Linear(T5_DIM, dim)
        self.task_proj = nn.Linear(dim, dim)
        self.requested = encoder
        if encoder == "t5":
            self._fill_from_cache(cache_dir, model_name, max_tokens)
        get_logger().info(f"text encoder: requested={encoder} using={'t5' if bool(self.t5_ready) else 'learned'}")

    def _fill_from_cache(self, cache_dir: str, model_name: str, max_tokens: int) -> None:
        try:  # any failure (no transformers, no cache) -> learned fallback
            from transformers import AutoTokenizer, T5EncoderModel
            tok = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir, local_files_only=True)
            enc = T5EncoderModel.from_pretrained(model_name, cache_dir=cache_dir, local_files_only=True).eval()
            batch = tok(TASK_PROMPTS, padding="max_length", truncation=True, max_length=max_tokens, return_tensors="pt")
            with torch.no_grad():
                states = enc(**batch).last_hidden_state
            self.t5_states.copy_(states)
            self.t5_mask.copy_(batch["attention_mask"].bool())
            self.t5_ready.fill_(True)
        except Exception as exc:  # noqa: BLE001
            get_logger().info(f"T5 cache unavailable ({type(exc).__name__}); using learned task embeddings")

    @property
    def uses_t5(self) -> bool:
        return bool(self.t5_ready)

    def tokens(self, task: int, batch: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """(tokens (B,T,D), mask (B,T) True = real token) of one task prompt."""
        if self.uses_t5:
            tok, mask = self.t5_proj(self.t5_states[task]), self.t5_mask[task]
        else:
            tok = self.learned[task]
            mask = torch.ones(tok.shape[0], dtype=torch.bool, device=tok.device)
        return tok[None].expand(batch, -1, -1), mask[None].expand(batch, -1)

    def task_embedding(self, task: int, batch: int) -> torch.Tensor:
        """(B,D) task embedding = Linear(masked mean of the task tokens)."""
        tok, mask = self.tokens(task, 1)
        m = mask[..., None].float()
        emb = self.task_proj((tok * m).sum(1) / m.sum(1).clamp(min=1.0))
        return emb.expand(batch, -1)

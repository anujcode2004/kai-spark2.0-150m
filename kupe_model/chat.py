"""ChatML template and the loss mask for post-training.

Format: <|im_start|>role\ncontent<|im_end|>\n, repeated per turn. Loss is
computed on assistant turns only (content + the closing <|im_end|>), built
by walking the conversation TURN BY TURN and recording which token spans
came from an assistant message — never by string-searching the rendered
text, which breaks the moment a turn's content itself contains a role
marker or "<|im_end|>" substring.
"""
from __future__ import annotations

from kupe_tokenizer.hf_wrapper import KupeTokenizer

ROLE_ORDER = ("system", "user", "assistant")


def render_and_mask(tokenizer: KupeTokenizer, turns: list[dict], max_len: int) -> tuple[list[int], list[int]]:
    """turns: [{"role": "system"|"user"|"assistant", "content": str}, ...]
    Returns (input_ids, labels) where labels[i] == -100 for any position
    that should NOT receive loss (prompt/user/system tokens, and padding)."""
    im_start = tokenizer.im_start_id
    im_end = tokenizer.im_end_id
    newline_ids = tokenizer.encode("\n")

    input_ids: list[int] = []
    labels: list[int] = []

    for turn in turns:
        role = turn["role"]
        content = turn["content"]
        role_ids = tokenizer.encode(role)
        content_ids = tokenizer.encode(content)

        segment = [im_start] + role_ids + newline_ids + content_ids + [im_end] + newline_ids
        input_ids.extend(segment)

        if role == "assistant":
            # loss on content + the closing <|im_end|>, NOT on "<|im_start|>assistant\n"
            prefix_len = 1 + len(role_ids) + len(newline_ids)
            seg_labels = [-100] * prefix_len + content_ids + [im_end] + [-100] * len(newline_ids)
        else:
            seg_labels = [-100] * len(segment)
        labels.extend(seg_labels)

    input_ids = input_ids[:max_len]
    labels = labels[:max_len]
    return input_ids, labels

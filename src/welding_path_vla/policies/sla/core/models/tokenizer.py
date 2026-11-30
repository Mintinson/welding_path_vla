import logging
from pathlib import Path

import numpy as np
import sentencepiece


class PaligemmaTokenizer:
    """保留上游 Pi0.5 文本与状态编码，使用显式本地词表。

    Args:
        max_len: 提示词和离散状态的最大 token 数量。
        tokenizer_path: 已下载的 PaliGemma SentencePiece 模型路径。
    """

    def __init__(self, max_len: int = 200, tokenizer_path: str | Path | None = None):
        self._max_len = max_len

        if tokenizer_path is None:
            raise ValueError("必须提供本地 tokenizer_path；SLA 核心不会隐式下载词表。")
        self._tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer_path))

    def tokenize(
        self,
        prompt: str,
        state: np.ndarray | None = None,
        *,
        use_discrete_state_format: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        cleaned_text = prompt.strip().replace("_", " ").replace("\n", " ")
        use_discrete_state_format = (
            state is not None if use_discrete_state_format is None else use_discrete_state_format
        )
        if use_discrete_state_format:
            state_text = ""
            if state is not None:
                discretized_state = np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
                state_text = f", State: {' '.join(map(str, discretized_state))}"
            full_prompt = f"Task: {cleaned_text}{state_text};\nAction: "
            tokens = self._tokenizer.encode(full_prompt, add_bos=True)
        else:
            # This is the Pi0 format, where the state is part of the continuous action expert input.
            # tokenize "\n" separately as the "start of answer" token
            tokens = self._tokenizer.encode(cleaned_text, add_bos=True) + self._tokenizer.encode("\n")
        tokens_len = len(tokens)
        if tokens_len < self._max_len:
            padding = [False] * (self._max_len - tokens_len)
            mask = [True] * tokens_len + padding
            tokens = tokens + padding
        else:
            if len(tokens) > self._max_len:
                logging.warning(
                    f"Token length ({len(tokens)}) exceeds max length ({self._max_len}), truncating. "
                    "Consider increasing the `max_token_len` in your model config if this happens frequently."
                )
            tokens = tokens[: self._max_len]
            mask = [True] * self._max_len

        return np.asarray(tokens), np.asarray(mask)

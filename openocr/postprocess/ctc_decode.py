"""CTC greedy decoder matching PaddleOCR/PaddleX CTCLabelDecode."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np


class CTCLabelDecode:
    """Decode CTC probability/logit arrays of shape (B, T, C) to (text, score) pairs."""

    def __init__(self, character_dict: Sequence[str], use_space_char: bool = True) -> None:
        chars = list(character_dict)
        if use_space_char:
            chars.append(" ")
        self.character: List[str] = ["blank"] + chars
        self.ignored_tokens = {0}

    def __call__(self, preds: np.ndarray) -> List[Tuple[str, float]]:
        preds_idx = preds.argmax(axis=-1)
        preds_prob = preds.max(axis=-1)
        results: List[Tuple[str, float]] = []

        for batch_idx in range(preds_idx.shape[0]):
            token_indices = preds_idx[batch_idx]
            token_probs = preds_prob[batch_idx]
            chars: List[str] = []
            confs: List[float] = []
            prev_idx = -1
            for idx, prob in zip(token_indices, token_probs):
                idx_int = int(idx)
                if idx_int != prev_idx and idx_int not in self.ignored_tokens:
                    if 0 <= idx_int < len(self.character):
                        chars.append(self.character[idx_int])
                        confs.append(float(prob))
                prev_idx = idx_int
            text = "".join(chars)
            score = float(np.mean(confs)) if confs else 0.0
            results.append((text, score))
        return results

from __future__ import annotations

import random
from typing import Sequence


def apply_dld(sent_texts: Sequence[str], ratio: float, del_token: str = '[DEL]') -> str:
    """Document-Level Deletion: replace a subset of sentences with [DEL]."""
    if ratio <= 0 or not sent_texts:
        return "\n".join(sent_texts)

    n = len(sent_texts)
    k = max(1, int(n * ratio))
    idx = set(random.sample(range(n), k=min(k, n)))
    out = [del_token if i in idx else s for i, s in enumerate(sent_texts)]
    return "\n".join(out)

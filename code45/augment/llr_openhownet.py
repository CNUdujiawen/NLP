from __future__ import annotations

import random
import warnings
from functools import lru_cache


class OpenHowNetSynonymReplacer:
    """LLR via OpenHowNet nearest words (sememe-based similarity).

    Notes
    -----
    OpenHowNet resources are loaded lazily by the package. On some servers the
    Python package is installed, but the required data files are not downloaded,
    which causes repeated lookup exceptions and a strong CPU bottleneck. This
    wrapper disables itself after the first hard failure and falls back to the
    original token.
    """

    def __init__(self, top_k: int = 10, language: str = 'zh'):
        self.language = language
        self.top_k = top_k
        self.enabled = False
        self._warned = False
        self.hownet = None

        try:
            import OpenHowNet  # type: ignore
            self.hownet = OpenHowNet.HowNetDict(init_sim=True)
            self.enabled = True
        except Exception as exc:
            warnings.warn(
                f'OpenHowNet initialization failed; LLR will be disabled. '
                f'Run `python -m code45.check_openhownet` once. Detail: {exc}',
                RuntimeWarning,
            )

    def _disable(self, exc: Exception) -> None:
        self.enabled = False
        if not self._warned:
            warnings.warn(
                f'OpenHowNet lookup failed; disabling LLR for the rest of the run. '
                f'Run `python -m code45.check_openhownet` once. Detail: {exc}',
                RuntimeWarning,
            )
            self._warned = True

    @lru_cache(maxsize=50000)
    def candidates(self, word: str) -> tuple[str, ...]:
        word = (word or '').strip()
        if not word or not self.enabled or self.hownet is None:
            return tuple()

        try:
            cand = self.hownet.get_nearest_words(word, language=self.language, K=self.top_k, merge=True)
            if not cand:
                return tuple()

            out: list[str] = []
            seen: set[str] = set()
            for w in cand:
                w = str(w).strip()
                if not w or w == word or w in seen:
                    continue
                seen.add(w)
                out.append(w)
            return tuple(out)
        except Exception as exc:
            self._disable(exc)
            return tuple()

    def replace(self, word: str, p: float = 0.5) -> str:
        if not self.enabled:
            return word
        if random.random() > p:
            return word
        cand = self.candidates(word)
        if not cand:
            return word
        return random.choice(cand)

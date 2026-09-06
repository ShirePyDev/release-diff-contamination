"""A small, explicit MinHash + LSH implementation (no datasketch dependency).

MinHash in one paragraph: represent each document as a set of shingles. Pick a
random permutation of the shingle universe and record the FIRST shingle of the
document under that permutation. For two documents, the probability that this
"minimum" agrees is exactly their Jaccard similarity. Repeat with `num_perm`
independent permutations and the fraction of agreeing positions estimates
Jaccard, with standard error ~1/sqrt(num_perm).

Permutations are simulated the usual way, as universal hashes
    h_i(x) = (a_i * x + b_i) mod p
over 64-bit shingle hashes.
"""
from __future__ import annotations

import numpy as np

MERSENNE = (1 << 61) - 1


def shingles(text: str, k: int = 5) -> set[str]:
    """Word k-grams. Short texts fall back to their full word set."""
    words = text.lower().split()
    if len(words) < k:
        return set(words) or {text.lower()}
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def hash_shingles(sh: set[str]) -> np.ndarray:
    return np.fromiter((hash(s) & 0xFFFFFFFFFFFFFFF for s in sh), dtype=np.uint64,
                       count=len(sh))


class MinHasher:
    def __init__(self, num_perm: int = 128, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.num_perm = num_perm
        self.a = rng.integers(1, MERSENNE, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, MERSENNE, size=num_perm, dtype=np.uint64)

    def signature(self, sh: set[str]) -> np.ndarray:
        x = hash_shingles(sh)
        if x.size == 0:
            return np.full(self.num_perm, np.uint64(MERSENNE))
        # (a * x + b) mod p, vectorised over perms x shingles
        h = (np.outer(self.a, x) + self.b[:, None]) % np.uint64(MERSENNE)
        return h.min(axis=1)

    def signatures(self, docs: list[set[str]]) -> np.ndarray:
        return np.vstack([self.signature(d) for d in docs])


def estimate(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    return float((sig_a == sig_b).mean())


def lsh_candidates(sigs: np.ndarray, bands: int) -> set[tuple[int, int]]:
    """Banding: two docs are candidates if any band of rows matches exactly.

    A pair with true Jaccard s survives with probability 1-(1-s^r)^bands,
    where r = num_perm / bands. More bands -> higher recall, more candidates.
    """
    n, num_perm = sigs.shape
    rows = num_perm // bands
    cand: set[tuple[int, int]] = set()
    for band in range(bands):
        block = sigs[:, band * rows:(band + 1) * rows]
        buckets: dict[bytes, list[int]] = {}
        for i in range(n):
            buckets.setdefault(block[i].tobytes(), []).append(i)
        for members in buckets.values():
            if len(members) > 1:
                for ii in range(len(members)):
                    for jj in range(ii + 1, len(members)):
                        cand.add((members[ii], members[jj]))
    return cand

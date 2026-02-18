"""
scoring.py — zero-shot mutational effect scoring using ESM-2 masked marginal scoring.

Scoring approach (Meier et al. 2021, ESM-1v):
  For each position i:
    1. Replace residue with <mask>
    2. Forward pass through ESM-2
    3. Extract logits at position i for the 20 standard amino acids
    4. Compute log-softmax -> log-probabilities
    5. score(i, mut) = log P(mut | context) - log P(wt | context)

  Negative scores = likely deleterious; positive = likely neutral/beneficial.
"""

import hashlib
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, EsmForMaskedLM

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "facebook/esm2_t33_650M_UR50D"

# Standard 20 amino acids in alphabetical order — this defines the column order
# of the score matrix returned by score_sequence().
AA_ALPHABET = list("ACDEFGHIKLMNPQRSTVWY")
assert len(AA_ALPHABET) == 20

CACHE_DIR = Path(__file__).parent.parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_name: str = DEFAULT_MODEL):
    """
    Load ESM-2 tokenizer and model, selecting the best available device.

    Returns
    -------
    tokenizer : transformers.PreTrainedTokenizer
    model     : EsmForMaskedLM  (in eval mode, moved to device)
    device    : torch.device
    """
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"Loading {model_name} on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = EsmForMaskedLM.from_pretrained(model_name)
    model.eval()
    model.to(device)
    print("Model loaded.")
    return tokenizer, model, device


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------

def _cache_path(sequence: str) -> Path:
    """Return the cache file path for a given sequence (keyed by MD5 hash)."""
    seq_hash = hashlib.md5(sequence.encode()).hexdigest()
    return CACHE_DIR / f"{seq_hash}.npy"


def _load_cache(sequence: str) -> np.ndarray | None:
    """Return cached score matrix if it exists, else None."""
    path = _cache_path(sequence)
    if path.exists():
        return np.load(path)
    return None


def _save_cache(sequence: str, scores: np.ndarray) -> None:
    """Save score matrix to disk cache."""
    np.save(_cache_path(sequence), scores)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_sequence(
    sequence: str,
    tokenizer,
    model: EsmForMaskedLM,
    device: torch.device,
    use_cache: bool = True,
    verbose: bool = True,
) -> np.ndarray:
    """
    Compute masked marginal scores for all positions and amino acids.

    Parameters
    ----------
    sequence : str
        Protein sequence in single-letter code.
    tokenizer : transformers tokenizer
    model : EsmForMaskedLM
    device : torch.device
    use_cache : bool
        If True, load from / save to disk cache.
    verbose : bool
        If True, print progress.

    Returns
    -------
    np.ndarray of shape (L, 20)
        scores[i, j] = log P(AA_ALPHABET[j] | mask at i) - log P(wt_i | mask at i)
        Wildtype column is always 0.0 by construction.
    """
    if use_cache:
        cached = _load_cache(sequence)
        if cached is not None:
            if verbose:
                print(f"Loaded scores from cache (shape {cached.shape}).")
            return cached

    L = len(sequence)
    scores = np.zeros((L, 20), dtype=np.float32)

    # Pre-tokenize the full sequence to get token IDs for each AA
    # ESM tokenizer adds [CLS] and [EOS] tokens, so position i in the sequence
    # corresponds to token index i+1 in the encoded tensor.
    encoding = tokenizer(sequence, return_tensors="pt")
    input_ids = encoding["input_ids"].to(device)  # shape: (1, L+2)

    # Get the token ID for each of the 20 standard AAs
    aa_token_ids = [tokenizer.convert_tokens_to_ids(aa) for aa in AA_ALPHABET]

    mask_token_id = tokenizer.mask_token_id

    with torch.no_grad():
        for i in range(L):
            if verbose and i % 50 == 0:
                print(f"  Scoring position {i+1}/{L} ...")

            # Clone and mask position i (token index i+1 due to [CLS])
            masked_ids = input_ids.clone()
            masked_ids[0, i + 1] = mask_token_id

            logits = model(masked_ids).logits  # shape: (1, L+2, vocab_size)
            pos_logits = logits[0, i + 1, :]   # shape: (vocab_size,)

            # Log-softmax over full vocabulary
            log_probs = F.log_softmax(pos_logits, dim=-1)

            # Wildtype token
            wt_aa = sequence[i]
            wt_token_id = tokenizer.convert_tokens_to_ids(wt_aa)
            wt_log_prob = log_probs[wt_token_id].item()

            # Score for each of the 20 AAs
            for j, tok_id in enumerate(aa_token_ids):
                scores[i, j] = log_probs[tok_id].item() - wt_log_prob

    if use_cache:
        _save_cache(sequence, scores)
        if verbose:
            print(f"Scores saved to cache: {_cache_path(sequence)}")

    return scores


# ---------------------------------------------------------------------------
# Convenience lookup
# ---------------------------------------------------------------------------

def get_score(scores: np.ndarray, position: int, mut_aa: str) -> float:
    """
    Look up the score for a specific mutation.

    Parameters
    ----------
    scores : np.ndarray, shape (L, 20)
    position : int
        1-indexed position.
    mut_aa : str
        Single-letter mutant amino acid.

    Returns
    -------
    float
        Log-likelihood difference score.
    """
    j = AA_ALPHABET.index(mut_aa)
    return float(scores[position - 1, j])


# ---------------------------------------------------------------------------
# Quick self-test: score first 20 aa of TP53
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.sequences import TP53_SEQUENCE, TP53_HOTSPOTS

    TEST_SEQ = TP53_SEQUENCE[:20]
    print(f"\nScoring first 20 aa of TP53: {TEST_SEQ}")

    tokenizer, model, device = load_model()
    scores = score_sequence(TEST_SEQ, tokenizer, model, device, use_cache=False, verbose=True)

    print(f"\nScore matrix shape: {scores.shape}  (expected (20, 20))")
    assert scores.shape == (20, 20), f"Shape mismatch: {scores.shape}"

    print("\nWildtype diagonal should all be 0.0:")
    for i, aa in enumerate(TEST_SEQ):
        wt_score = scores[i, AA_ALPHABET.index(aa)]
        print(f"  pos {i+1} ({aa}): wt score = {wt_score:.4f}")

    print("\nSample scores for position 1 (M), all substitutions:")
    for j, aa in enumerate(AA_ALPHABET):
        print(f"  M1{aa}: {scores[0, j]:+.3f}")

    print("\nAll assertions passed. Scoring module looks correct.")

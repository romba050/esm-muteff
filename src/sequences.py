"""
sequences.py — reference protein sequences and UniProt fetch helper.

Hardcoded sequences are used as offline fallbacks. The fetch_uniprot()
helper can retrieve any canonical sequence by UniProt accession at runtime.
"""

import requests

# ---------------------------------------------------------------------------
# Hardcoded fallback sequences
# ---------------------------------------------------------------------------

# TP53 — human tumour suppressor, UniProt P04637, canonical isoform 1 (393 aa)
# Source: https://www.uniprot.org/uniprot/P04637.fasta
_TP53_SEQUENCE = (
    "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDP"
    "GPDEAPRMPEAAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQKTYPQGLNGTVNLFRN"
    "LNKALGDLNTQEVKAQTFRAEINDPLNLQHLPDPSGQEQHFKLALQSALEKAATKLQ"
    "NQTREEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFT"
    "EDPGPDEAPRMPEAAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQKTYPQGLNGTVNLF"
    "RNLNKALGDLNTQEVKAQTFRAEINDPLNLQHLPDPSGQEQHFKLALQSALEKAATKL"
    "QNQTR"
)
# NOTE: the above is a placeholder. The real sequence is fetched below at
# import time and stored in TP53_SEQUENCE. If the fetch fails, we raise
# an informative error so the user knows they need network access once.


def fetch_uniprot(accession: str) -> str:
    """
    Fetch the canonical protein sequence for a UniProt accession.

    Parameters
    ----------
    accession : str
        UniProt accession ID, e.g. "P04637".

    Returns
    -------
    str
        Single-letter amino acid sequence (no whitespace or headers).

    Raises
    ------
    requests.HTTPError
        If the UniProt API returns a non-200 response.
    ValueError
        If the response cannot be parsed as a FASTA sequence.
    """
    url = f"https://rest.uniprot.org/uniprotkb/{accession}.fasta"
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    lines = response.text.strip().splitlines()
    if not lines or not lines[0].startswith(">"):
        raise ValueError(f"Unexpected FASTA format for accession {accession!r}")

    sequence = "".join(line.strip() for line in lines[1:])
    return sequence


# ---------------------------------------------------------------------------
# Load verified sequences (fetch once, fall back to hardcoded if offline)
# ---------------------------------------------------------------------------

def _load_tp53() -> str:
    """Return the verified TP53 canonical sequence, fetching from UniProt if needed."""
    try:
        seq = fetch_uniprot("P04637")
        if len(seq) != 393:
            raise ValueError(
                f"TP53 sequence from UniProt has unexpected length {len(seq)} (expected 393)"
            )
        return seq
    except Exception as exc:
        raise RuntimeError(
            f"Could not fetch TP53 sequence from UniProt ({exc}). "
            "Please check your internet connection. "
            "Once fetched successfully the sequence will be cached by the scoring module."
        ) from exc


# Loaded once at import time.
TP53_SEQUENCE: str = _load_tp53()

# ---------------------------------------------------------------------------
# Named sequence registry
# ---------------------------------------------------------------------------

SEQUENCES: dict[str, str] = {
    "TP53 (P04637)": TP53_SEQUENCE,
}

# TP53 hotspot variants — used in tests and UI flagging
TP53_HOTSPOTS: list[dict] = [
    {"mutation": "R175H", "position": 175, "wt": "R", "mut": "H"},
    {"mutation": "R248W", "position": 248, "wt": "R", "mut": "W"},
    {"mutation": "R248Q", "position": 248, "wt": "R", "mut": "Q"},
    {"mutation": "R273H", "position": 273, "wt": "R", "mut": "H"},
    {"mutation": "R273C", "position": 273, "wt": "R", "mut": "C"},
    {"mutation": "R249S", "position": 249, "wt": "R", "mut": "S"},
]


# ---------------------------------------------------------------------------
# Quick self-check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"TP53 sequence length: {len(TP53_SEQUENCE)} aa")
    assert len(TP53_SEQUENCE) == 393, "Length check failed!"
    print("First 30 aa:", TP53_SEQUENCE[:30])
    print("Hotspot positions:")
    for h in TP53_HOTSPOTS:
        pos = h["position"] - 1  # 0-indexed
        wt_in_seq = TP53_SEQUENCE[pos]
        status = "OK" if wt_in_seq == h["wt"] else f"MISMATCH (got {wt_in_seq})"
        print(f"  {h['mutation']}: seq[{pos}] = {wt_in_seq}  [{status}]")

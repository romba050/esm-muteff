---
title: ESM-2 Mutational Scanner
emoji: 🧬
colorFrom: red
colorTo: blue
sdk: docker
pinned: false
---

# esm-muteff

Zero-shot mutational scanning of protein sequences using Meta's ESM-2 protein language model.

## What it does

Runs **masked marginal scoring** across every position in a protein sequence to predict the effect of all possible single amino acid substitutions. Results are displayed as an interactive heatmap. Negative scores = likely deleterious; positive = likely neutral/beneficial.

## Demo protein: TP53

The default demo scans the full TP53 tumour suppressor (393 aa). Known pathogenic hotspot mutations (R175H, R248W, R248Q, R273H, R273C, R249S) visibly stand out as high-impact — this serves as the built-in sanity check.

## Usage

```bash
pip install -r requirements.txt
streamlit run app.py
```

## How scoring works

1. For each position `i`, mask the amino acid.
2. Run ESM-2 forward pass, extract logits at position `i`.
3. Compute log-softmax → log-probabilities.
4. Score = `log P(mutant | context) − log P(wildtype | context)`

This approach follows Meier et al. (2021) ESM-1v, a well-validated zero-shot variant effect predictor.

## Model

`facebook/esm2_t33_650M_UR50D` (~2.5 GB, downloaded once and cached locally). Runs on CPU or Apple Silicon MPS backend.

## References

- Lin et al. (2023) *Evolutionary-scale prediction of atomic-level protein structure with a language model.* Science.
- Meier et al. (2021) *Language models enable zero-shot prediction of the effects of mutations on protein function.* NeurIPS.

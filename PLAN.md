# esm-muteff — Project Plan

## Goal

Build a one-page web app that performs **zero-shot mutational scanning** of a protein sequence
using Meta's ESM-2 protein language model. The app lets a user select (or paste) a protein
sequence, runs per-position log-likelihood scoring for all 20 amino acid substitutions, and
displays the result as an interactive heatmap. The primary demo case is the TP53 tumour
suppressor — known pathogenic hotspot mutations (R175H, R248W, R248Q, R273H, R273C,
R249S) should visibly stand out as high-impact, providing a built-in sanity check.

This project is a **portfolio piece** targeting a Data Scientist in AI / bioinformatics role. It
should demonstrate:
- Practical use of a biomedical foundation model (ESM-2)
- Clean, well-structured Python code
- A working, publicly accessible demo

---

## Background — how the scoring works

ESM-2 is a protein language model (encoder-only transformer, analogous to BERT) trained on
~250M protein sequences. It learns context-dependent amino acid probabilities. We exploit this
with **masked marginal scoring**:

1. For each position `i` in the sequence, replace the amino acid with `<mask>`.
2. Run a forward pass and extract the logits at position `i`.
3. Convert to log-probabilities via log-softmax.
4. The score for substituting wildtype `wt` → mutant `mut` at position `i` is:
   `score(i, mut) = log P(mut | context) - log P(wt | context)`
5. Negative scores = likely deleterious; positive = likely neutral or beneficial.

This is the same approach used in the ESM-1v paper (Meier et al. 2021) and is a well-validated
zero-shot variant effect predictor.

---

## Model

- **Model:** `facebook/esm2_t33_650M_UR50D` from HuggingFace
- **Library:** `transformers` (AutoTokenizer + EsmForMaskedLM)
- **Inference:** runs **locally** — weights (~2.5 GB) are downloaded once and cached in
  `~/.cache/huggingface/`. Nothing is sent to any server.
- **Hardware:** runs on CPU or Apple M2 MPS backend (PyTorch). For TP53 (393 aa), full
  scanning takes ~2–5 min on CPU, ~30–60s on MPS. Results should be cached to disk so the
  UI feels snappy after the first run.
- **Cost:** $0 for local inference. HuggingFace Spaces free tier for hosting.

---

## File structure

```
esm-muteff/
├── README.md
├── PLAN.md                  ← this file
├── requirements.txt
├── src/
│   ├── scoring.py           ← core ESM-2 inference: masked marginal scoring
│   ├── sequences.py         ← hardcoded reference sequences + metadata
│   └── visualization.py     ← plotly heatmap generation
├── app.py                   ← Streamlit entrypoint
└── tests/
    └── test_scoring.py      ← sanity checks against known TP53 hotspot variants
```

---

## Module responsibilities

### `src/sequences.py`
- A dict of named sequences to populate a dropdown in the UI.
- Start with: TP53 (canonical human, UniProt P04637), and optionally BRCA1 or EGFR.
- Also expose a helper to fetch a sequence by UniProt ID via the UniProt REST API, so the
  user can optionally enter any accession.
- For the demo, the TP53 canonical isoform sequence should be hardcoded so the app works
  offline.

### `src/scoring.py`
- `load_model(model_name: str) -> tuple[tokenizer, model]`
  Load and cache the ESM-2 model. Use `torch.device("mps")` if available, else `"cpu"`.
- `score_sequence(sequence: str, tokenizer, model, device) -> np.ndarray`
  Returns a `(L × 20)` numpy array of log-likelihood difference scores, where L is sequence
  length and 20 is the standard amino acid alphabet (alphabetical order: ACDEFGHIKLMNPQRSTVWY).
  Iterates over each position, masks it, runs inference, extracts logits for the 20 AA tokens,
  computes log-softmax, subtracts the wildtype log-probability.
- Cache the result to disk as a `.npy` file keyed by a hash of the sequence, so repeated
  runs on the same input are instant.

### `src/visualization.py`
- `make_heatmap(scores: np.ndarray, sequence: str) -> plotly.graph_objects.Figure`
  Produces a Plotly heatmap with:
  - x-axis: position in sequence (1-indexed), labelled with wildtype AA + position (e.g. R175)
  - y-axis: 20 amino acids
  - colour: log-likelihood difference score (diverging colorscale, white = neutral, red =
    deleterious, blue = beneficial)
  - The wildtype amino acid at each position should be visually marked (e.g. a small dot or
    outlined cell) so it reads as a zero-reference.
  - Hover tooltip: shows "WildtypeAA → MutantAA | position | score"
- For long sequences (>200 aa), default to showing a sliding window of 100 positions with
  a range slider, to keep the heatmap readable.

### `app.py`
- Streamlit app with:
  - Sidebar: protein selector dropdown (TP53 default) + optional UniProt ID text input
  - A "Run scoring" button — triggers inference if no cache exists, otherwise loads from cache
  - Progress bar / spinner during inference
  - Main panel: the Plotly heatmap (full width)
  - Below the heatmap: a small table of the top 20 most deleterious predicted mutations,
    with a column flagging known ClinVar pathogenic variants (hardcode a short list for TP53)
  - A short explanatory paragraph below the heatmap for non-expert readers

---

## Known TP53 hotspot variants to validate against (hardcode in tests + UI)

These are well-established pathogenic mutations; they should all score as strongly deleterious:

| Mutation | Position | WT | Mut |
|----------|----------|----|-----|
| R175H    | 175      | R  | H   |
| R248W    | 248      | R  | W   |
| R248Q    | 248      | R  | Q   |
| R273H    | 273      | R  | H   |
| R273C    | 273      | R  | C   |
| R249S    | 249      | R  | S   |

---

## requirements.txt (starting point)

```
torch
transformers
streamlit
plotly
numpy
pandas
requests
```

Note: on macOS M2, install PyTorch via `pip install torch` — MPS support is included by
default in recent PyTorch versions. No separate CUDA install needed.

---

## Deployment (HuggingFace Spaces)

- Create a new Space at huggingface.co/spaces, SDK: **Docker**, hardware: CPU Basic (free).
  HuggingFace no longer offers Streamlit as a named SDK — Docker is the correct choice and
  gives full control.
- Add a `Dockerfile` to the repo root that installs dependencies and runs Streamlit:
  ```dockerfile
  FROM python:3.11-slim
  WORKDIR /app
  COPY requirements.txt .
  RUN pip install --no-cache-dir -r requirements.txt
  COPY . .
  EXPOSE 7860
  CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0"]
  ```
  Note: HuggingFace Spaces expects the app to listen on port **7860**.
- Because the model weights are large (~2.5 GB) and inference on CPU is slow, the deployed
  Space should **pre-cache** scoring results for the default proteins (TP53, etc.) and commit
  the `.npy` cache files to the repo. This way the live demo loads instantly from cache and
  only falls back to live inference if the user pastes a custom sequence.
- No `packages.txt` needed with Docker — all system deps go in the Dockerfile.

---

## Suggested implementation order

1. Set up the repo, venv, install dependencies.
2. Implement `sequences.py` — hardcode TP53 sequence, verify length = 393 aa.
3. Implement `scoring.py` — test interactively in a notebook or `__main__` block on a short
   subsequence (first 20 aa) to verify shapes and scores before running the full protein.
4. Run full TP53 scan, inspect output, verify hotspots look deleterious. Save cache.
5. Implement `visualization.py` — get the heatmap looking good with a known result.
6. Wire everything into `app.py`.
7. Write tests in `test_scoring.py`.
8. Deploy to HuggingFace Spaces.

---

## References

- ESM-2 paper: Lin et al. (2023) *Evolutionary-scale prediction of atomic-level protein structure
  with a language model.* Science.
- ESM-1v scoring approach: Meier et al. (2021) *Language models enable zero-shot prediction
  of the effects of mutations on protein function.* NeurIPS.
- HuggingFace model card: https://huggingface.co/facebook/esm2_t33_650M_UR50D

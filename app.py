"""
app.py — Streamlit entrypoint for ESM-2 mutational scanning.

Run with:
    streamlit run app.py
"""

import streamlit as st

st.set_page_config(
    page_title="ESM-2 Mutational Scanner",
    page_icon="🧬",
    layout="wide",
)

import numpy as np

from src.sequences import SEQUENCES, TP53_HOTSPOTS, fetch_uniprot
from src.scoring import load_model, score_sequence, AA_ALPHABET
from src.visualization import make_heatmap, make_top_mutations_table, TP53_KNOWN_PATHOGENIC

# ---------------------------------------------------------------------------
# Model — loaded once and cached across Streamlit reruns
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading ESM-2 model (~2.5 GB, first run only)…")
def get_model():
    return load_model()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🧬 ESM-2 Mutational Scanner")
    st.markdown(
        "Zero-shot prediction of amino acid substitution effects "
        "using Meta's [ESM-2](https://huggingface.co/facebook/esm2_t33_650M_UR50D) "
        "protein language model."
    )
    st.divider()

    # Protein selector
    protein_choice = st.selectbox(
        "Select a protein",
        options=list(SEQUENCES.keys()) + ["Custom UniProt ID", "Paste sequence"],
        index=0,
    )

    sequence = None
    seq_label = protein_choice

    if protein_choice == "Custom UniProt ID":
        uniprot_id = st.text_input("UniProt accession", placeholder="e.g. P04637")
        if uniprot_id:
            with st.spinner(f"Fetching {uniprot_id} from UniProt…"):
                try:
                    sequence = fetch_uniprot(uniprot_id.strip())
                    seq_label = uniprot_id.strip()
                    st.success(f"Fetched: {len(sequence)} aa")
                except Exception as e:
                    st.error(f"Failed to fetch {uniprot_id}: {e}")

    elif protein_choice == "Paste sequence":
        pasted = st.text_area(
            "Paste single-letter amino acid sequence",
            height=150,
            placeholder="MEEPQSDPSV…",
        )
        if pasted:
            sequence = "".join(pasted.upper().split())
            seq_label = f"Custom ({len(sequence)} aa)"

    else:
        sequence = SEQUENCES[protein_choice]

    st.divider()

    run_btn = st.button("▶ Run scoring", type="primary", use_container_width=True)

    st.divider()
    st.caption(
        "Inference runs **locally** — no data is sent to any server. "
        "Results are cached to disk after the first run."
    )

# ---------------------------------------------------------------------------
# Main panel
# ---------------------------------------------------------------------------

st.title("ESM-2 Zero-Shot Mutational Scanner")

if sequence is None:
    st.info("Select a protein in the sidebar and click **Run scoring** to begin.")
    st.stop()

st.markdown(f"**Sequence:** `{seq_label}` — {len(sequence)} amino acids")

# Show hotspot info for TP53
is_tp53 = (protein_choice == "TP53 (P04637)")
known_pathogenic = TP53_KNOWN_PATHOGENIC if is_tp53 else set()

# Check cache without loading the model
from src.scoring import _load_cache, _cache_path
cached_scores = _load_cache(sequence)

if not run_btn and cached_scores is None:
    st.info("Click **Run scoring** in the sidebar to start inference.")
    st.stop()

if run_btn or cached_scores is not None:
    if cached_scores is not None and not run_btn:
        scores = cached_scores
        st.caption("Loaded from cache — instant results.")
    else:
        tokenizer, model, device = get_model()
        if cached_scores is not None:
            scores = cached_scores
            st.caption("Loaded from cache — instant results.")
        else:
            progress_bar = st.progress(0, text="Scoring positions…")
            status_text = st.empty()

            # Custom verbose callback via monkey-patching isn't straightforward in
            # Streamlit; run with verbose=False and show a spinner instead.
            with st.spinner(
                f"Running ESM-2 inference on {len(sequence)} positions… "
                f"(~{max(1, len(sequence)//10)} seconds on MPS)"
            ):
                scores = score_sequence(
                    sequence,
                    tokenizer,
                    model,
                    device,
                    use_cache=True,
                    verbose=False,
                )
            progress_bar.empty()
            status_text.empty()
            st.success("Scoring complete! Results cached for next run.")

    # --- Heatmap ---
    st.subheader("Mutational Scanning Heatmap")
    fig = make_heatmap(scores, sequence)
    st.plotly_chart(fig, use_container_width=True)

    # --- Top mutations table ---
    st.subheader("Top 20 Most Deleterious Predicted Mutations")
    df = make_top_mutations_table(scores, sequence, n=20, known_pathogenic=known_pathogenic)

    # Style the "Known Pathogenic" column
    def highlight_pathogenic(row):
        if row["Known Pathogenic"] == "Yes":
            return ["background-color: #ffe0e0"] * len(row)
        return [""] * len(row)

    st.dataframe(
        df.style.apply(highlight_pathogenic, axis=1),
        use_container_width=True,
        height=400,
    )

    if is_tp53:
        st.caption(
            "Rows highlighted in red are known ClinVar pathogenic variants "
            "(R175H, R248W, R248Q, R273H, R273C, R249S)."
        )

    # --- Hotspot highlight for TP53 ---
    if is_tp53:
        st.subheader("Known TP53 Hotspot Scores")
        hotspot_rows = []
        for h in TP53_HOTSPOTS:
            from src.scoring import get_score
            s = get_score(scores, h["position"], h["mut"])
            hotspot_rows.append({
                "Mutation": h["mutation"],
                "Position": h["position"],
                "WT": h["wt"],
                "Mutant": h["mut"],
                "Score": round(s, 3),
            })
        import pandas as pd
        st.dataframe(pd.DataFrame(hotspot_rows), use_container_width=True, hide_index=True)

    # --- Explainer ---
    st.divider()
    st.markdown("""
### How this works

This tool uses **masked marginal scoring** with Meta's ESM-2 protein language model
(650M parameters, trained on ~250M protein sequences).

For each position in the sequence:
1. The amino acid is replaced with a `[MASK]` token.
2. ESM-2 predicts the probability of every amino acid at that position, given all surrounding context.
3. The score for a substitution is: **log P(mutant | context) − log P(wildtype | context)**

**Negative scores** mean the model considers the substitution unlikely given the evolutionary context —
a signal that the mutation may disrupt protein function. **Positive scores** suggest the substitution
is tolerated or even favoured.

This approach (Meier et al. 2021, ESM-1v) is a well-validated zero-shot variant effect predictor
with no training on labelled variant data.

*Note: this is a computational prediction only, not a clinical assessment.*
""")

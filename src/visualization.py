"""
visualization.py — Plotly heatmap for mutational scanning results.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.scoring import AA_ALPHABET

# TP53 known pathogenic hotspots (for flagging in tables)
TP53_KNOWN_PATHOGENIC = {
    "R175H", "R248W", "R248Q", "R273H", "R273C", "R249S",
}


def make_heatmap(scores: np.ndarray, sequence: str) -> go.Figure:
    """
    Build an interactive Plotly heatmap of mutational scanning scores.

    Parameters
    ----------
    scores : np.ndarray, shape (L, 20)
        Log-likelihood difference scores from score_sequence().
    sequence : str
        Wild-type protein sequence (length L).

    Returns
    -------
    plotly.graph_objects.Figure
    """
    L = len(sequence)
    assert scores.shape == (L, 20), f"Shape mismatch: {scores.shape} vs ({L}, 20)"

    # x-axis labels: "M1", "E2", ..., "S393"
    x_labels = [f"{aa}{i+1}" for i, aa in enumerate(sequence)]

    # Build hover text matrix: shape (20, L)  [y=AA, x=position]
    hover = []
    for j, mut_aa in enumerate(AA_ALPHABET):
        row = []
        for i, wt_aa in enumerate(sequence):
            s = scores[i, j]
            row.append(
                f"{wt_aa}{i+1}{mut_aa}<br>score: {s:+.3f}"
            )
        hover.append(row)

    # Score matrix transposed for heatmap: shape (20, L)
    z = scores.T  # rows = AA, cols = positions

    # Colour scale: diverging, white at 0, red negative (deleterious), blue positive
    colorscale = [
        [0.0,  "rgb(215,25,28)"],    # most deleterious
        [0.35, "rgb(253,174,97)"],
        [0.5,  "rgb(255,255,255)"],  # neutral (0)
        [0.65, "rgb(171,217,233)"],
        [1.0,  "rgb(44,123,182)"],   # most beneficial
    ]

    # Symmetric colour range centred on 0
    abs_max = float(np.percentile(np.abs(scores), 99))
    zmin, zmax = -abs_max, abs_max

    fig = go.Figure(go.Heatmap(
        z=z,
        x=x_labels,
        y=AA_ALPHABET,
        text=hover,
        hovertemplate="%{text}<extra></extra>",
        colorscale=colorscale,
        zmid=0,
        zmin=zmin,
        zmax=zmax,
        colorbar=dict(
            title="Log-likelihood<br>difference",
            thickness=15,
            len=0.8,
        ),
    ))

    # Overlay wildtype markers: small white squares on the WT diagonal
    wt_x = x_labels                          # one per position
    wt_y = list(sequence)                    # WT AA at each position
    wt_scores = [scores[i, AA_ALPHABET.index(aa)] for i, aa in enumerate(sequence)]
    wt_hover = [f"{aa}{i+1}{aa}<br>wildtype (score: 0.000)" for i, aa in enumerate(sequence)]

    fig.add_trace(go.Scatter(
        x=wt_x,
        y=wt_y,
        mode="markers",
        marker=dict(
            symbol="square",
            size=4,
            color="rgba(0,0,0,0)",
            line=dict(color="black", width=1),
        ),
        hovertemplate="%{text}<extra></extra>",
        text=wt_hover,
        name="Wildtype",
        showlegend=True,
    ))

    # For long sequences use a range slider so the heatmap stays readable
    layout_kwargs = dict(
        title=dict(text="ESM-2 Mutational Scanning — Log-likelihood Differences", x=0.5),
        xaxis=dict(
            title="Position (wildtype AA + number)",
            tickangle=-45,
            tickfont=dict(size=9),
        ),
        yaxis=dict(
            title="Mutant amino acid",
            tickfont=dict(size=11),
        ),
        plot_bgcolor="white",
        legend=dict(x=1.12, y=0.5),
        margin=dict(l=60, r=150, t=60, b=100),
        height=520,
    )

    if L > 200:
        # Show first 100 positions by default; add range slider
        layout_kwargs["xaxis"].update(dict(
            range=[-0.5, 99.5],
            rangeslider=dict(visible=True, thickness=0.05),
        ))

    fig.update_layout(**layout_kwargs)

    return fig


def make_top_mutations_table(
    scores: np.ndarray,
    sequence: str,
    n: int = 20,
    known_pathogenic: set[str] | None = None,
) -> pd.DataFrame:
    """
    Return a DataFrame of the top-n most deleterious predicted mutations.

    Parameters
    ----------
    scores : np.ndarray, shape (L, 20)
    sequence : str
    n : int
        Number of top mutations to return.
    known_pathogenic : set[str] | None
        Set of mutation strings (e.g. {"R175H"}) to flag in the table.
        Defaults to TP53_KNOWN_PATHOGENIC.

    Returns
    -------
    pd.DataFrame with columns: Mutation, Position, WT, Mutant, Score, Known Pathogenic
    """
    if known_pathogenic is None:
        known_pathogenic = TP53_KNOWN_PATHOGENIC

    rows = []
    for i in range(len(sequence)):
        wt = sequence[i]
        for j, mut in enumerate(AA_ALPHABET):
            if mut == wt:
                continue
            mutation_str = f"{wt}{i+1}{mut}"
            rows.append({
                "Mutation": mutation_str,
                "Position": i + 1,
                "WT": wt,
                "Mutant": mut,
                "Score": round(float(scores[i, j]), 3),
                "Known Pathogenic": "Yes" if mutation_str in known_pathogenic else "",
            })

    df = (
        pd.DataFrame(rows)
        .sort_values("Score")
        .head(n)
        .reset_index(drop=True)
    )
    df.index += 1  # 1-indexed rank
    return df

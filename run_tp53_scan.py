"""
One-off script: run full TP53 scan, verify hotspots are deleterious, save cache.
Run with: uv run python run_tp53_scan.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.sequences import TP53_SEQUENCE, TP53_HOTSPOTS
from src.scoring import load_model, score_sequence, get_score, AA_ALPHABET

print(f"TP53 length: {len(TP53_SEQUENCE)} aa")

tokenizer, model, device = load_model()
scores = score_sequence(TP53_SEQUENCE, tokenizer, model, device, use_cache=True, verbose=True)

print(f"\nFull score matrix shape: {scores.shape}  (expected ({len(TP53_SEQUENCE)}, 20))")
assert scores.shape == (len(TP53_SEQUENCE), 20)

print("\n--- Hotspot verification ---")
print(f"{'Mutation':<10} {'Score':>8}  {'Deleterious?'}")
print("-" * 35)
all_deleterious = True
for h in TP53_HOTSPOTS:
    s = get_score(scores, h["position"], h["mut"])
    deleterious = s < 0
    flag = "YES" if deleterious else "NO <-- UNEXPECTED"
    if not deleterious:
        all_deleterious = False
    print(f"{h['mutation']:<10} {s:>+8.3f}  {flag}")

print()
if all_deleterious:
    print("All hotspot mutations score as deleterious (negative). Sanity check PASSED.")
else:
    print("WARNING: some hotspot mutations did not score as deleterious!")

# Show the 10 most deleterious predicted mutations overall
import numpy as np
import pandas as pd

rows = []
for i in range(len(TP53_SEQUENCE)):
    wt = TP53_SEQUENCE[i]
    for j, aa in enumerate(AA_ALPHABET):
        if aa == wt:
            continue
        rows.append({
            "position": i + 1,
            "wt": wt,
            "mut": aa,
            "mutation": f"{wt}{i+1}{aa}",
            "score": scores[i, j],
        })

df = pd.DataFrame(rows).sort_values("score")
print("\nTop 10 most deleterious predicted mutations:")
print(df.head(10).to_string(index=False))

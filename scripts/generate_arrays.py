"""Write data/candidates.jsonl (2040 arrays) and data/arrays.jsonl (the 400 kept)."""
import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atomarrays import dataset  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", type=Path, default=ROOT / "data")
    args = p.parse_args()

    pool = dataset.generate_pool(args.seed)
    dataset.check_with_pulser(pool)
    print(f"{len(pool)} candidates, all accepted by Pulser AnalogDevice")
    kept = dataset.select(pool, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    dataset.save(pool, args.out / "candidates.jsonl")
    dataset.save(kept, args.out / "arrays.jsonl")
    print(f"{len(kept)} arrays kept")
    for key in ("class", "family", "n", "split", "role"):
        print(f"  {key}: {dict(Counter(r[key] for r in kept))}")

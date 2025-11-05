from pathlib import Path
import csv, json
import numpy as np

ROOT = Path("./dataset")
INDEX = ROOT / "index.csv"

def scan_split(split: str):
    items = []
    with open(INDEX, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if r["split"] == split:
                items.append(r["name"])
    present = set()
    counts = {}
    for name in items:
        lb = np.load(ROOT / "labels" / f"{split}__{name}.npy")
        u, c = np.unique(lb, return_counts=True)
        for k, v in zip(u.tolist(), c.tolist()):
            k = int(k); v = int(v)
            present.add(k)
            counts[k] = counts.get(k, 0) + v
    return sorted(present), {int(k): int(v) for k, v in counts.items()}

def main():
    result = {}
    for split in ["train", "val", "test"]:
        present, counts = scan_split(split)
        result[split] = {"present": present, "counts": counts}
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
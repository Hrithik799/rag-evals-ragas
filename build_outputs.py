import json
import time
import argparse
from rag import build_rag

p = argparse.ArgumentParser()
p.add_argument("--persist-dir", default="chroma_db/cs1000_co200")
p.add_argument("--k", type=int, default=4)
p.add_argument("--out", required=True)
args = p.parse_args()

ask = build_rag(args.persist_dir, args.k)

with open("eval_set.json", encoding="utf-8") as f:
    items = json.load(f)

rows = []
for i, item in enumerate(items, 1):
    for attempt in range(3):
        try:
            out = ask(item["question"])
            break
        except Exception as e:
            print(f"  retry {attempt + 1} after error: {e}")
            time.sleep(15)
    else:
        raise RuntimeError("failed after 3 attempts")
    rows.append({
        "question": item["question"],
        "ground_truth": item["ground_truth"],
        "answer": out["answer"],
        "contexts": out["contexts"],
    })
    print(f"[{i}/{len(items)}] {item['question'][:60]}")
    time.sleep(6)

with open(args.out, "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=2, ensure_ascii=False)
print(f"Saved {len(rows)} rows to {args.out}")
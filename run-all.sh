#!/usr/bin/env bash
# One command for the whole exercise: index, deterministic retrieval metrics,
# pipeline runs, deterministic gates, model-graded trend.
# Everything runs locally against Ollama. No API cost.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1

echo "== 1. index =="
python3 rag.py index

echo; echo "== 2. retrieval, deterministic, no LLM =="
python3 eval_retrieval.py --k 1 3 5

echo; echo "== 3. pipeline runs (12 questions x ${RUNS:-3} attempts) =="
rm -f runs/trace.jsonl
python3 rag.py run --runs "${RUNS:-3}"

echo; echo "== 4. gates and judge =="
python3 eval_answers.py

echo; echo "== 5. trace =="
python3 - <<'PY'
import collections, statistics
import rag
rows, skipped = rag.read_trace()
print(f"  spans: {len(rows)} in runs/trace.jsonl" + (f", {skipped} unreadable" if skipped else ""))
by = collections.defaultdict(list)
for r in rows:
    by[r["span"]].append(r["duration_ms"])
for span, ds in by.items():
    print(f"  {span:<10} n={len(ds):<4} median {statistics.median(ds):>6.0f} ms  max {max(ds):>6.0f} ms")
tok = [r for r in rows if r.get("output_tokens")]
if tok:
    print(f"  tokens     prompt median {statistics.median([r['prompt_tokens'] for r in tok]):.0f}"
          f"  output median {statistics.median([r['output_tokens'] for r in tok]):.0f}")
PY

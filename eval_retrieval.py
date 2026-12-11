#!/usr/bin/env python3
"""Deterministic retrieval evaluation. No LLM involved, therefore reproducible.

This is the layer most people skip: if the right passage was never retrieved,
the generated answer cannot be grounded and grading the text tells you nothing.

Usage:
  python3 eval_retrieval.py              recall@3 and MRR with the current index
  python3 eval_retrieval.py --k 1 3 5    sweep over k
"""
import argparse
import json
import os

import rag

HERE = os.path.dirname(os.path.abspath(__file__))


def evaluate(idx, questions, k):
    rows, recall_hits, rr_sum, scored = [], 0, 0.0, 0
    for q in questions:
        gold = set(q["gold_docs"])
        hits = rag.retrieve(idx, q["q"], k)
        docs = [h["doc"] for h in hits]
        if not gold:                                  # unanswerable: nothing to retrieve
            rows.append((q["id"], q["kind"], "n/a", "n/a", docs))
            continue
        scored += 1
        hit = bool(gold & set(docs))
        recall_hits += hit
        rr = 0.0
        for i, d in enumerate(docs, 1):
            if d in gold:
                rr = 1.0 / i
                break
        rr_sum += rr
        rows.append((q["id"], q["kind"], "yes" if hit else "NO", f"{rr:.2f}", docs))
    recall = recall_hits / scored if scored else 0.0
    mrr = rr_sum / scored if scored else 0.0
    return rows, recall, mrr, scored


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="+", default=[3])
    a = ap.parse_args()
    idx = rag.load_index()
    questions = json.load(open(os.path.join(HERE, "questions.json")))
    print(f"index: {len(idx['chunks'])} chunks, embed_model={idx['embed_model']}, "
          f"chunk_chars={idx['chunk_chars']}\n")
    for k in a.k:
        rows, recall, mrr, n = evaluate(idx, questions, k)
        print(f"=== k={k} ===")
        print(f"{'id':<5}{'kind':<13}{'gold hit':<10}{'RR':<6}retrieved")
        for qid, kind, hit, rr, docs in rows:
            print(f"{qid:<5}{kind:<13}{hit:<10}{rr:<6}{', '.join(docs)}")
        print(f"\nrecall@{k} = {recall:.2f}   MRR = {mrr:.2f}   "
              f"(over {n} questions with a gold document)\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Promptfoo custom provider: wraps the whole RAG pipeline, not just the model call.

Promptfoo calls this with the rendered prompt (here: the bare question) and expects
JSON on stdout. Because the provider is the pipeline, promptfoo assertions grade
retrieval plus generation together, which is what a client cares about.

Referenced from promptfooconfig.yaml as:
  providers:
    - id: exec:python3 pf_provider.py
"""
import json
import sys

import rag


def main():
    question = sys.stdin.read().strip() or (sys.argv[1] if len(sys.argv) > 1 else "")
    if not question:
        print(json.dumps({"error": "empty prompt"}))
        return
    r = rag.answer(question, qid="promptfoo")
    print(json.dumps({
        "output": r["answer"],
        "metadata": {"sources": [h["doc"] for h in r["hits"]],
                     "scores": [h["score"] for h in r["hits"]]},
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()

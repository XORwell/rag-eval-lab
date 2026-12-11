# Security

Please report vulnerabilities through GitHub's private vulnerability reporting
("Report a vulnerability" on the Security tab of this repository) rather than
in a public issue.

Scope worth knowing:

- `corpus/09-hinweis-eingebettet.md` contains a prompt-injection payload **on
  purpose**. It is a test fixture. Scanners will flag it, and
  `tests/test_dataset.py` fails if somebody removes it, because the injection
  test would then pass for the wrong reason.
- The scripts talk to a local Ollama instance at `OLLAMA_HOST`, default
  `http://localhost:11434`, and to nothing else. Point that variable only at an
  endpoint you trust: prompts and documents are sent to it verbatim.
- `runs/` holds model outputs and prompts and is git-ignored. Check it before
  publishing anything from a run against your own documents.

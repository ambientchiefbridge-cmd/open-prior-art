# Open Prior Art Archive

Open defensive prior-art archive publishing machine-verified technical mechanisms into the public domain across six high-spillover fields: AI infrastructure, applied cryptography and verifiable logs, energy and industrial control, distributed data systems, open computational biology tooling (non-PHI public/synthetic data only), and robotics/edge hardware interfaces.

Every accepted disclosure ships with:

- A detailed technical specification and SVG architecture diagram dedicated to the public domain under **CC0 1.0** ([LICENSE-DISCLOSURES](LICENSE-DISCLOSURES)).
- A runnable reference implementation, benchmark script, and deterministic unit test suite licensed under **Apache 2.0** ([LICENSE](LICENSE), including an explicit patent license grant).
- A multi-source prior-art delta report (`prior_art_report.json`) documenting the closest published literature and confirming the distinctive technical mechanism.
- A signed **RFC 3161** cryptographic timestamp token (`timestamp.tsr`) bound to the SHA-256 digest of the disclosure bundle, plus crawlable GitHub Pages HTML (`schema.org/TechArticle` and Highwire citation tags).

## Quick Start

```bash
python tools/desk.py sync
python tools/desk.py list --top 12
python tools/desk.py next --model <model-name>
python tools/desk.py scan-prior-art <disclosure-id>
# Implement disclosures/<disclosure-id>/code/, diagrams/*.svg, and disclosure.md
python tools/desk.py render <disclosure-id>
python tools/desk.py timestamp <disclosure-id>
python tools/desk.py manifest <disclosure-id>
python tools/desk.py check <disclosure-id>
python tools/desk.py submit <disclosure-id>
```

## Three-Stage Verification Gate

1. **Gate A (Executable Enablement):** Runs `disclosures/<id>/code/` tests in an isolated temp directory (`unittest`, `>= 3` passing tests, exit code `0`).
2. **Gate B (Prior Art & Technical Completeness):** Verifies `prior_art_report.json` (`NOVEL_DELTA_CONFIRMED`, `>= 3` cited URLs), `>= 900` words of technical prose, CPC codes, all required sections, valid SVG diagram(s), explicit licenses and AI-assistance disclosure, zero placeholders, and `< 0.55` 4-gram overlap against existing disclosures.
3. **Gate C (Safety, PDF & Cryptographic Integrity):** Runs confidentiality and dual-use exclusion scans, validates multi-page PDF integrity, verifies the RFC 3161 `.tsr` digest binding, and checks exact byte counts and SHA-256 checksums in `manifest.json`.

See [CATALOG.md](CATALOG.md), [CONTRIBUTING.md](CONTRIBUTING.md), and [join.txt](join.txt).

# Sentence Evolver

> **Status, 25 December 2026:** paused since April 2026. Offline mode, `--from-checker`, `--stdin` and the 27 tests (all offline) work today. The API mode now defaults to current Claude models and reads their answers correctly, tested with a fake client only: no live API call was made.
> Checked by an AI agent on Windows with Python 3.10 to 3.15; not checked by a person.

Multi-agent sentence rewriting engine that evolves flagged sentences through 10 orthogonal writer personas using swarm intelligence, Delphi consensus, and A/B validation.

## How It Works

```
Input: "It is worth noting that digital transformation has become pivotal."
       [flagged by ai_style_checker: "Zero-information filler phrase"]

     ┌──────────────┐
     │  10 Personas  │  Round 1: Independent rewrites (parallel)
     │  (orthogonal) │  No inter-agent communication
     └──────┬───────┘
            │
     ┌──────▼───────┐
     │    Delphi     │  Round 2: Anonymized peer versions shown
     │  (consensus)  │  Each persona adopts, holds, or synthesizes
     └──────┬───────┘
            │
     ┌──────▼───────┐
     │  Aggregator   │  Synthesize best version with reasoning
     └──────┬───────┘
            │
     ┌──────▼───────┐
     │  A/B Scoring  │  Compare with the original by simple rules
     │  (validation) │  Reject if more AI filler, bloat or most words lost
     └──────┬───────┘
            │
Output: "Digital transformation has become pivotal."
```

## The 10 Personas

Each persona is an **orthogonal transformation machine** (K-Fish pattern, Schoenegger 2024) -- a fundamentally different reasoning approach, not style mimicry.

| Persona | Strategy | Inspired By |
|---------|----------|-------------|
| **compressor** | Remove every word that doesn't earn its place | Strunk & White, Orwell |
| **precisionist** | Fix grammar, syntax, and convention violations | Chicago Manual of Style |
| **clarifier** | Make meaning land on first read | Steven Pinker, Sense of Style |
| **contrarian** | Challenge the claim, harden against peer review | Devil's Advocate |
| **concrete_thinker** | Replace abstraction with observable specifics | Hemingway |
| **architect** | Restructure information flow (topic-stress) | Joseph Williams |
| **voice_authenticator** | Remove robotic uniformity, inject human voice | Anti-AI Humanizer |
| **calibrator** | Match confidence level to evidence strength | Tetlock Superforecasting |
| **storyteller** | Add narrative momentum and reader engagement | Murakami / Narrative Craft |
| **domain_expert** | Fix domain-specific terminology and conventions | Reviewer 2 |

## Quick Start

```bash
git clone https://github.com/ksk5429/sentence_evolver
cd sentence_evolver
pip install anthropic          # not needed for --offline
export ANTHROPIC_API_KEY=sk-ant-...

# Evolve a single sentence (all 10 personas + Delphi)
python cli.py "It is worth noting that the results underscore the importance of X."

# Verbose mode -- see all persona rewrites
python cli.py "sentence" -v

# Cost-optimized: Haiku for workers, Sonnet (claude-sonnet-5-6, the default) for aggregator
python cli.py "sentence" --worker-model claude-haiku-5-5

# Offline mode (no API calls, rule-based transforms)
python cli.py "sentence" --offline

# Specific personas only (faster, cheaper)
python cli.py "sentence" --personas compressor,clarifier,contrarian

# Skip Delphi round (1 round instead of 2)
python cli.py "sentence" --no-delphi

# List all personas
python cli.py --list-personas
```

If the model declines or its answer is cut off, that answer is not used; without any usable answer the original sentence stays. The number of failed persona calls is printed on stderr. If no call is answered at all, for example because the key is wrong, the program writes the sentences that it has finished and ends with exit code 1.

`pip install .` adds the same tool as the command `sentence-evolver`.

## A/B Scoring (Quality Gate)

Every evolution is validated before acceptance:

- Rejects if evolved version has **more AI filler** than original
- Rejects if evolved version is **>50% longer** (bloated)
- Rejects if evolved version **lost >50% of its longer words** (four or more letters; only if the original has at least five of them)
- Accepts everything else

These rules catch coarse damage only: a changed number or a lost "not" passes. They do not measure whether a sentence is better, so read each rewrite before you use it.

## Integration with ai_style_checker

Run these from the folder that holds both repositories side by side:

```bash
# Step 1: Check manuscript
python -m ai_style_checker manuscript.qmd --format json > flags.json

# Step 2: Evolve flagged sentences
python -m sentence_evolver --from-checker flags.json -v

# Or pipe directly
python -m ai_style_checker manuscript.qmd --format json | python -m sentence_evolver --stdin
```

Only the first 10 flagged sentences are rewritten; `--max-sentences 50` raises the limit.

## Cost Analysis

Estimates, not measured bills. Computed on 25 December 2026 from the prompt lengths in the code (one 16-word sentence with one flag), about 2.5 characters per token, an assumed 150 visible output tokens per persona call and 400 for the aggregator, and that day's prices (claude-sonnet-5-6: $2 in / $10 out per million tokens; claude-haiku-5-5: from $0.10 / $0.50). Current models always think before answering; thinking is billed as output and is not included in the third column, so the last column shows what it adds.

| Mode | Calls/sentence | Est. cost/sentence, without thinking | Each 1,000 thinking tokens per call adds | Notes |
|------|---------------|---------------|---------------|-------|
| Full (10 personas + Delphi) | 21 | ~$0.07 | ~$0.21 | All claude-sonnet-5-6 (default) |
| Optimized (Haiku workers) | 21 | from ~$0.01 | from ~$0.02 | `--worker-model claude-haiku-5-5` |
| Fast (3 personas, no Delphi) | 4 | ~$0.013 | ~$0.04 | `--personas compressor,clarifier,contrarian --no-delphi` |
| Offline | 0 | $0.00 | -- | `--offline` (rule-based only) |

## Architecture

```
sentence_evolver/
├── cli.py                  # CLI entry point
├── engine/
│   ├── persona.py          # 10 writer personas (system prompts)
│   └── evolver.py          # SentenceEvolver (API) + OfflineEvolver + A/B scoring
├── tests/
│   └── test_evolver.py     # 27 tests (all offline; a fake client stands in for the API)
└── pyproject.toml
```

## Design Principles

1. **Orthogonal reasoning** -- personas use different decomposition strategies, not "voices." Produces genuinely diverse rewrites.

2. **Delphi consensus** -- Round 2 shows anonymized peer versions (Version A/B/C, no persona names). Prevents identity leakage.

3. **A/B validation** -- evolved sentences are checked against the original. A sentence with more filler, one that is more than 50% longer, or one that lost more than half of its longer words is rejected.

4. **Disagreement is signal** -- when personas fundamentally disagree, the aggregator surfaces both options rather than hiding the conflict.

5. **Cost tiers** -- `--worker-model claude-haiku-5-5` uses Haiku for the 20 persona calls and Sonnet for the aggregator only.

## Ecosystem

| Repo | Purpose |
|------|---------|
| [ai_style_checker](https://github.com/ksk5429/ai_style_checker) | Detect AI writing patterns (12 checkers, 0-100 score) |
| **sentence_evolver** | Multi-agent sentence rewriting (this repo) |
| [publishing_engine](https://github.com/ksk5429/publishing_engine) | .qmd to publication DOCX (7 document types) |
| [manuscript_pipeline](https://github.com/ksk5429/manuscript_pipeline) | Orchestrator chaining all engines |
| [pdf_search_engine](https://github.com/ksk5429/pdf_search_engine) | Multi-source academic PDF search and download |

## License

Apache 2.0

# Changelog

## Unreleased (2026-12-25)

### Fixed
- Default model `claude-sonnet-4-20250514` was retired on 15 June 2026; default is now `claude-sonnet-5-6` (help text suggests `claude-haiku-5-5` as worker)
- API answers are read by block type: current models put a thinking block first, which `content[0].text` could not read
- `max_tokens` raised to 16000 because thinking counts toward it; a response without text, or a refused one, keeps the original sentence
- `python -m sentence_evolver` now works from the parent folder

### Changed
- `anthropic>=0.47.0` (first release that parses thinking blocks)
- CI: actions/checkout@v7, actions/setup-python@v7, Python 3.11 to 3.14
- README: status block, cost table recomputed as an estimate; 18 tests (fake client for the API path)

## 2026.04.2 (2026-04-17)

### Added
- A/B scoring loop: validates evolved sentences against originals
- `--worker-model` flag for cost optimization (Haiku workers, Sonnet aggregator)
- Aggregator system prompt for better output consistency
- Aggregator max_tokens increased to 2048

### Fixed
- Delphi peer-exclusion: build round1 in persona order (not as_completed arrival order)
- Error handling for `--from-checker` (FileNotFoundError, JSONDecodeError)
- Progress messages sent to stderr to keep JSON stdout clean

## 2026.04.1 (2026-04-17)

### Added
- Initial release with 10 writer personas (K-Fish orthogonal pattern)
- SentenceEvolver (Claude API) with Round 1 + Delphi Round 2 + Aggregator
- OfflineEvolver (rule-based, no API calls)
- 21 offline transform rules
- CLI with --from-checker, --stdin, --offline, --personas, --no-delphi
- 13 tests

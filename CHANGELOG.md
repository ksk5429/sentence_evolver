# Changelog

## Unreleased (2026-12-25)

### Fixed
- Default model `claude-sonnet-4-20250514` was retired on 15 June 2026; default is now `claude-sonnet-5-6` (help text suggests `claude-haiku-5-5` as worker)
- API answers are read by block type: current models put a thinking block first, which `content[0].text` could not read
- `max_tokens` raised to 16000 because thinking counts toward it; a response without text, a refused one, or one that is cut off keeps the original sentence
- `python -m sentence_evolver` now works from the parent folder
- After a failed persona call, the Delphi round no longer shows a persona its own version as a peer version
- A sentence that the manuscript wraps over several lines is rewritten as a whole
- An API error no longer loses the finished sentences: a failed aggregator call keeps the best persona rewrite, and if no call is answered, the program writes what it has and ends with exit code 1
- Labels in bold are read, and quotation marks that belong to the sentence stay
- "NO CHANGE NEEDED" from the domain expert counts as the original sentence
- Failed persona calls are reported on stderr
- `--from-checker` and `--stdin` read what Windows PowerShell 5.1 writes (UTF-16, byte order mark)
- Console output no longer stops with `UnicodeEncodeError` when it is piped on Windows
- `pip install .` works with current setuptools, and the package version matches the release (2026.4.2)

### Changed
- `anthropic>=0.47.0` (first release that parses thinking blocks)
- CI: actions/checkout@v7, actions/setup-python@v7, Python 3.10 to 3.15, installs the package, read-only permissions
- README: status block, cost table recomputed as an estimate, what the A/B check does and does not show; 27 tests (fake client for the API path)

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

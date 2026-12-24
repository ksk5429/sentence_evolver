"""Tests for sentence_evolver engine.

Tests the offline evolver (no API calls needed) and persona definitions.
Run: python tests/test_evolver.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent))

import cli
from engine.persona import PERSONAS, get_persona, get_all_personas, Persona
from engine.evolver import OfflineEvolver, SentenceEvolver, _parse_rewrite, EvolutionResult


# ── Fake Claude client (no network, no API key) ───────────────────────

class _Block:
    def __init__(self, type_: str, text: str = ""):
        self.type = type_
        if type_ == "text":
            self.text = text
        else:
            self.thinking = ""
            self.signature = "sig"


class _Response:
    def __init__(self, blocks, stop_reason="end_turn"):
        self.content = blocks
        self.stop_reason = stop_reason


class _FakeMessages:
    """Answers like current models: a thinking block comes before the text."""

    def __init__(self, stop_reason="end_turn"):
        self.calls: list[dict] = []
        self.stop_reason = stop_reason

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.stop_reason == "max_tokens":
            return _Response([_Block("thinking")], stop_reason="max_tokens")
        if "Aggregator" in kwargs["messages"][-1]["content"]:
            text = "FINAL: Digital transformation has become pivotal.\nREASONING: shorter."
        else:
            text = "REWRITE: Digital transformation has become pivotal.\nCONFIDENCE: 0.8"
        return _Response([_Block("thinking"), _Block("text", text)], stop_reason=self.stop_reason)


class _FakeClient:
    def __init__(self, stop_reason="end_turn"):
        self.messages = _FakeMessages(stop_reason)


_FLAGGED = "It is worth noting that digital transformation has become pivotal."


def test_all_personas_defined():
    """All 10 personas should be registered."""
    assert len(PERSONAS) == 10, f"Expected 10 personas, got {len(PERSONAS)}"
    expected = {
        "compressor", "precisionist", "clarifier", "contrarian",
        "concrete_thinker", "architect", "voice_authenticator",
        "calibrator", "storyteller", "domain_expert",
    }
    assert set(PERSONAS.keys()) == expected, f"Missing: {expected - set(PERSONAS.keys())}"


def test_persona_fields():
    """Each persona should have all required fields."""
    for name, persona in PERSONAS.items():
        assert persona.name == name
        assert len(persona.style) > 5, f"{name}: style too short"
        assert len(persona.system_prompt) > 100, f"{name}: system_prompt too short"
        assert len(persona.description) > 10, f"{name}: description too short"


def test_get_persona():
    """get_persona should return the correct persona."""
    p = get_persona("compressor")
    assert p.name == "compressor"
    assert "Strunk" in p.style


def test_get_persona_invalid():
    """get_persona should raise for unknown persona."""
    try:
        get_persona("nonexistent")
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_get_all_personas():
    """get_all_personas should return all 10."""
    all_p = get_all_personas()
    assert len(all_p) == 10


def test_parse_rewrite():
    """_parse_rewrite should extract structured fields."""
    raw = """REWRITE: The model predicts capacity within 7%.
REMOVED: removed "It is worth noting that"
CONFIDENCE: 0.85"""
    rw = _parse_rewrite(raw, "compressor", "original text", 1)
    assert rw.rewritten == "The model predicts capacity within 7%."
    assert rw.confidence == 0.85
    assert rw.persona_name == "compressor"
    assert rw.round_num == 1


def test_parse_rewrite_fallback():
    """_parse_rewrite should handle missing fields gracefully."""
    raw = "Just some text without structured output"
    rw = _parse_rewrite(raw, "clarifier", "original", 1)
    assert rw.rewritten == "original"  # fallback to original
    assert rw.confidence == 0.5  # default


def test_offline_evolver_removes_filler():
    """OfflineEvolver should remove AI filler phrases."""
    evolver = OfflineEvolver()
    result = evolver.evolve(
        "It is worth noting that digital transformation has become pivotal.",
        ["Zero-information filler phrase"],
    )
    assert "worth noting" not in result.final_sentence.lower()
    assert len(result.final_sentence) < len(result.original)


def test_offline_evolver_removes_transitions():
    """OfflineEvolver should remove formulaic transitions."""
    evolver = OfflineEvolver()
    result = evolver.evolve("Furthermore, the results confirm our hypothesis.")
    assert not result.final_sentence.startswith("Furthermore")


def test_offline_evolver_simplifies():
    """OfflineEvolver should simplify verbose phrases."""
    evolver = OfflineEvolver()
    result = evolver.evolve("We did this in order to test the hypothesis.")
    assert "in order to" not in result.final_sentence
    assert "to test" in result.final_sentence


def test_offline_evolver_double_hedge():
    """OfflineEvolver should remove double hedges."""
    evolver = OfflineEvolver()
    result = evolver.evolve("The results could potentially indicate a trend.")
    assert "could potentially" not in result.final_sentence
    assert "could" in result.final_sentence.lower()


def test_offline_evolver_no_change():
    """OfflineEvolver should not change clean sentences."""
    evolver = OfflineEvolver()
    clean = "The model predicts monotonic capacity within 7%."
    result = evolver.evolve(clean)
    assert result.final_sentence == clean


def test_evolution_result_structure():
    """EvolutionResult should have all required fields."""
    evolver = OfflineEvolver()
    result = evolver.evolve("Furthermore, it is worth noting that X is Y.")
    assert isinstance(result, EvolutionResult)
    assert result.original != result.final_sentence
    assert len(result.round1_rewrites) >= 1
    assert isinstance(result.issue_flags, list)


def test_default_models_are_current():
    """The retired claude-sonnet-4-20250514 must not be the default."""
    evolver = SentenceEvolver(client=_FakeClient(), personas=["compressor"])
    assert evolver.model == "claude-sonnet-5-6"
    assert evolver.worker_model == "claude-sonnet-5-6"
    cheap = SentenceEvolver(client=_FakeClient(), worker_model="claude-haiku-5-5")
    assert cheap.worker_model == "claude-haiku-5-5"
    assert cheap.model == "claude-sonnet-5-6"


def test_api_reads_text_after_thinking_block():
    """Current models can put a thinking block first; the text must still be used."""
    client = _FakeClient()
    evolver = SentenceEvolver(
        client=client, personas=["compressor", "clarifier", "contrarian"], parallel=False,
    )
    result = evolver.evolve(_FLAGGED, ["Zero-information filler phrase"])
    assert result.final_sentence == "Digital transformation has become pivotal."
    assert all(rw.confidence == 0.8 for rw in result.round1_rewrites), \
        [rw.reasoning for rw in result.round1_rewrites]
    assert len(client.messages.calls) == 3 + 3 + 1  # round 1, Delphi, aggregator


def test_api_requests_fit_current_models():
    """No sampling parameters, no prefill, room for thinking in max_tokens."""
    client = _FakeClient()
    evolver = SentenceEvolver(
        client=client, worker_model="claude-haiku-5-5",
        personas=["compressor", "clarifier", "contrarian"],
    )
    evolver.evolve(_FLAGGED)
    for call in client.messages.calls:
        for banned in ("temperature", "top_p", "top_k"):
            assert banned not in call, f"{banned} is rejected by current models"
        assert "thinking" not in call or call["thinking"].get("type") == "adaptive"
        assert call["messages"][-1]["role"] == "user", "prefill is rejected"
        assert call["max_tokens"] >= 4096, "thinking counts toward max_tokens"
    models = [c["model"] for c in client.messages.calls]
    assert models[:-1] == ["claude-haiku-5-5"] * 6
    assert models[-1] == "claude-sonnet-5-6"


def test_api_without_text_keeps_original():
    """A response cut off before any text, or refused, must not crash or change the sentence."""
    for reason in ("max_tokens", "refusal"):
        evolver = SentenceEvolver(
            client=_FakeClient(stop_reason=reason), personas=["compressor"], parallel=False,
        )
        result = evolver.evolve(_FLAGGED)
        assert result.final_sentence == _FLAGGED
        assert result.round1_rewrites[0].confidence == 0.0
        assert reason in result.round1_rewrites[0].reasoning


def test_api_cut_off_answer_keeps_original():
    """The start of a rewrite is not a rewrite."""
    client = _FakeClient()
    client.messages.create = lambda **request: _Response(
        [_Block("thinking"), _Block("text", "REWRITE: Digital transformation has become")],
        stop_reason="max_tokens")
    result = SentenceEvolver(client=client, personas=["compressor"], parallel=False).evolve(_FLAGGED)
    assert result.final_sentence == _FLAGGED
    assert result.round1_rewrites[0].confidence == 0.0


def test_delphi_peers_when_one_persona_failed():
    """In round 2 a persona sees all versions that worked, except its own."""
    names = ["compressor", "clarifier", "contrarian", "architect"]
    by_prompt = {get_persona(name).system_prompt: name for name in names}
    seen = {}

    def create(**request):
        name = by_prompt.get(request["system"])  # None: the aggregator
        message = request["messages"][0]["content"]
        if name and "PEER VERSIONS" in message:
            seen[name] = {n for n in names if f"by {n}." in message}
        elif name == "compressor":
            raise ConnectionError("no connection")
        return _Response([_Block("text", f"REWRITE: by {name}.\nCONFIDENCE: 0.9")])

    client = _FakeClient()
    client.messages.create = create
    worked = set(names) - {"compressor"}
    for parallel in (True, False):
        seen.clear()
        SentenceEvolver(client=client, personas=names, parallel=parallel).evolve(_FLAGGED)
        assert seen == {name: worked - {name} for name in names}


def test_sentence_wrapped_over_several_lines():
    """ai_style_checker gives a sentence with the line breaks of the manuscript."""
    wrapped = "It is worth\nnoting that the results could\npotentially hold for all sites."
    result = OfflineEvolver().evolve(wrapped)
    assert result.final_sentence == "The results could hold for all sites."
    assert result.original == wrapped  # manuscript_pipeline looks for this text in the source
    clean = "The results hold for\nall sites."
    assert OfflineEvolver().evolve(clean).final_sentence == clean

    def create(**request):  # a model that repeats the sentence as it was given
        given = request["messages"][0]["content"].split("ORIGINAL SENTENCE:\n")[1].split("\n\n")[0]
        return _Response([_Block("text", f"REWRITE: {given}\nFINAL: {given}")])

    client = _FakeClient()
    client.messages.create = create
    result = SentenceEvolver(client=client, personas=["compressor"], parallel=False).evolve(clean)
    assert result.final_sentence == result.original == clean


def test_bold_labels_and_quotation_marks():
    """The label may be bold and the sentence quoted. Marks inside the sentence stay."""
    for answer, sentence in (
        ("**REWRITE:** The soil is dense.", "The soil is dense."),
        ("**REWRITE**: The soil is dense.", "The soil is dense."),
        ('REWRITE: "The soil is dense."', "The soil is dense."),
        ("REWRITE: 'The soil's state is dense.'", "The soil's state is dense."),
        ('REWRITE: Its "state" is "dense"', 'Its "state" is "dense"'),
        ("REWRITE: *In situ* tests agree.", "*In situ* tests agree."),
    ):
        client = _FakeClient()
        client.messages.create = lambda **request: _Response(
            [_Block("text", answer + "\n" + answer.replace("REWRITE", "FINAL"))])
        result = SentenceEvolver(client=client, personas=["compressor"], parallel=False).evolve(
            "The soil is very dense.")
        assert result.round1_rewrites[0].rewritten == result.final_sentence == sentence, answer


def test_no_change_needed_means_the_original():
    for answer in ("NO CHANGE NEEDED", "[NO CHANGE NEEDED]", '"No changes needed."'):
        raw = f"REWRITE: {answer}\nTECHNICAL_FIXES: none\nCONFIDENCE: 0.9"
        assert _parse_rewrite(raw, "domain_expert", "original", 1).rewritten == "original", answer


def test_python_m_from_parent_folder():
    """README: `python -m sentence_evolver` must work from the parent folder."""
    import subprocess
    repo = Path(__file__).resolve().parent.parent
    if repo.name != "sentence_evolver":
        return  # clone has another folder name; the command cannot apply
    out = subprocess.run(
        [sys.executable, "-m", "sentence_evolver", "--list-personas"],
        cwd=str(repo.parent), capture_output=True, text=True, timeout=60,
    )
    assert out.returncode == 0, out.stderr[-500:]
    assert "compressor" in out.stdout


def _run_cli(*args, stdin=b"", **env):
    repo = Path(__file__).resolve().parent.parent
    return subprocess.run([sys.executable, str(repo / "cli.py"), *args], capture_output=True,
                          input=stdin, env={**os.environ, **env}, timeout=60)


def test_cli_runs_on_a_legacy_code_page():
    """The persona descriptions hold characters that cp949 and other code pages lack."""
    result = _run_cli("--list-personas", PYTHONUTF8="0", PYTHONIOENCODING="cp949")
    assert result.returncode == 0, result.stderr.decode("cp949", "replace")
    assert b"domain_expert" in result.stdout


def test_reports_in_utf8_and_utf16():
    """Windows PowerShell 5.1 writes files as UTF-16 and can pipe a byte order mark."""
    report = json.dumps({"results": [{"issues": [
        {"context": "Moreover, X holds.", "message": "transition", "severity": "warning"},
        {"context": "", "message": "about a paragraph", "severity": "warning"},
    ]}]})
    for encoding in ("utf-8", "utf-8-sig", "utf-16"):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "flags.json"
            path.write_text(report, encoding=encoding)
            from_file = _run_cli("--from-checker", str(path), "--offline", "--format", "json")
            piped = _run_cli("--stdin", "--offline", "--format", "json", stdin=path.read_bytes())
        for result in (from_file, piped):
            assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
            assert [r["evolved"] for r in json.loads(result.stdout)] == ["X holds."]


def test_failed_persona_calls_are_reported():
    """A wrong --worker-model must not look like "nothing to improve"."""
    client = _FakeClient()
    answer = client.messages.create

    def create(**request):
        if request["model"] == "retired-model":
            raise RuntimeError("404 not found")
        return answer(**request)

    client.messages.create = create
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.object(cli, "SentenceEvolver",
                           lambda **options: SentenceEvolver(client=client, **options)), \
            mock.patch.object(sys, "argv", ["cli.py", _FLAGGED, "--worker-model", "retired-model"]), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        cli.main()
    assert "20 persona calls gave no answer. Error: 404 not found" in err.getvalue()


def test_api_failure_keeps_finished_work():
    """A failed aggregator call keeps the best rewrite; without any answer the program stops."""
    workers = {p.system_prompt for p in get_all_personas()}

    def create(**request):
        message = request["messages"][0]["content"]
        if "Third" in message:
            raise ConnectionError("no connection")
        if request["system"] in workers:
            return _Response([_Block("text", "REWRITE: Shorter now.\nCONFIDENCE: 0.9")])
        if "Second" in message:
            raise ConnectionError("overloaded")
        return _Response([_Block("text", "FINAL: Best of all.")])

    client = _FakeClient()
    client.messages.create = create
    report = json.dumps({"results": [{"issues": [
        {"context": f"{n} sentence.", "message": "filler", "severity": "warning"}
        for n in ("First", "Second", "Third", "Fourth")]}]})
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.object(cli, "SentenceEvolver",
                           lambda **options: SentenceEvolver(client=client, **options)), \
            mock.patch.object(sys, "argv", ["cli.py", "--stdin", "--format", "json"]), \
            mock.patch.object(sys, "stdin", io.TextIOWrapper(io.BytesIO(report.encode()))), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            cli.main()
            code = 0
        except SystemExit as e:
            code = e.code
    assert [r["evolved"] for r in json.loads(out.getvalue())] == ["Best of all.", "Shorter now."]
    assert "Aggregator call failed (overloaded)" in err.getvalue()
    assert "no API call was answered. ConnectionError: no connection" in err.getvalue()
    assert code == 1


# ── Runner ────────────────────────────────────────────────────────────

def run_all():
    tests = [
        test_default_models_are_current,
        test_api_reads_text_after_thinking_block,
        test_api_requests_fit_current_models,
        test_api_without_text_keeps_original,
        test_api_cut_off_answer_keeps_original,
        test_delphi_peers_when_one_persona_failed,
        test_sentence_wrapped_over_several_lines,
        test_bold_labels_and_quotation_marks,
        test_no_change_needed_means_the_original,
        test_python_m_from_parent_folder,
        test_cli_runs_on_a_legacy_code_page,
        test_reports_in_utf8_and_utf16,
        test_failed_persona_calls_are_reported,
        test_api_failure_keeps_finished_work,
        test_all_personas_defined,
        test_persona_fields,
        test_get_persona,
        test_get_persona_invalid,
        test_get_all_personas,
        test_parse_rewrite,
        test_parse_rewrite_fallback,
        test_offline_evolver_removes_filler,
        test_offline_evolver_removes_transitions,
        test_offline_evolver_simplifies,
        test_offline_evolver_double_hedge,
        test_offline_evolver_no_change,
        test_evolution_result_structure,
    ]

    passed = 0
    failed = 0
    errors = []

    for test in tests:
        name = test.__name__
        try:
            test()
            passed += 1
            print(f"  PASS  {name}")
        except AssertionError as e:
            failed += 1
            errors.append((name, str(e)))
            print(f"  FAIL  {name}: {e}")
        except Exception as e:
            failed += 1
            errors.append((name, f"{type(e).__name__}: {e}"))
            print(f"  ERROR {name}: {type(e).__name__}: {e}")

    print(f"\n{passed} passed, {failed} failed out of {len(tests)} tests")

    if errors:
        print("\nFailures:")
        for name, msg in errors:
            print(f"  {name}: {msg}")

    return failed == 0


if __name__ == "__main__":
    print("Running sentence_evolver tests...\n")
    success = run_all()
    sys.exit(0 if success else 1)

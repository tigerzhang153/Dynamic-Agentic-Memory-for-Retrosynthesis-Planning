"""
Tests for retro_mem.agent.smiles_corrector — the LLM post-hoc SMILES
corrector (EMNLP 2025 "How to Make LLMs Generate 100% Valid Molecules?",
Algorithm 1). Uses a fake call_llm so no live API call is made.
Run with: python -m pytest retro_mem/tests/test_smiles_corrector.py -v
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from retro_mem.agent.smiles_corrector import correct_invalid_smiles, _extract_smiles


class TestExtractSmiles:
    def test_plain_json(self):
        assert _extract_smiles('{"smiles": "CCO"}') == "CCO"

    def test_code_fenced_json(self):
        assert _extract_smiles('```json\n{"smiles": "CCO"}\n```') == "CCO"

    def test_surrounding_prose(self):
        assert _extract_smiles('Sure, here you go: {"smiles": "CCO"} hope this helps') == "CCO"

    def test_unparseable_returns_none(self):
        assert _extract_smiles("not json at all") is None

    def test_missing_key_returns_none(self):
        assert _extract_smiles('{"molecule": "CCO"}') is None


class TestCorrectInvalidSmiles:
    def test_fixed_on_first_round(self):
        calls = []

        def fake_llm(system, prompt):
            calls.append(prompt)
            return '{"smiles": "CC(=O)Oc1ccccc1"}'

        result = correct_invalid_smiles("CC(=O)Oc1ccccc1)", fake_llm)
        assert result == "CC(=O)Oc1ccccc1"
        assert len(calls) == 1
        assert "Invalid SMILES: CC(=O)Oc1ccccc1)" in calls[0]

    def test_fixed_on_second_round(self):
        responses = iter([
            '{"smiles": "still(broken"}',
            '{"smiles": "CCO"}',
        ])

        def fake_llm(system, prompt):
            return next(responses)

        result = correct_invalid_smiles("bad_smiles(", fake_llm, max_rounds=2)
        assert result == "CCO"

    def test_exhausts_max_rounds_without_fix(self):
        call_count = {"n": 0}

        def fake_llm(system, prompt):
            call_count["n"] += 1
            return f'{{"smiles": "still_broken_{call_count["n"]}("}}'

        result = correct_invalid_smiles("bad(", fake_llm, max_rounds=2)
        assert result is None
        assert call_count["n"] == 2

    def test_model_repeats_same_broken_string_stops_early(self):
        """No progress guard: if the model reproduces the exact same
        (still-invalid) string, stop instead of burning the full round
        budget on a loop that will never converge."""
        call_count = {"n": 0}

        def fake_llm(system, prompt):
            call_count["n"] += 1
            return '{"smiles": "bad_smiles("}'

        result = correct_invalid_smiles("bad_smiles(", fake_llm, max_rounds=5)
        assert result is None
        assert call_count["n"] == 1

    def test_unparseable_response_returns_none(self):
        result = correct_invalid_smiles("bad(", lambda s, p: "I cannot help with that")
        assert result is None

    def test_llm_exception_returns_none(self):
        def raising_llm(system, prompt):
            raise RuntimeError("rate limited")

        result = correct_invalid_smiles("bad(", raising_llm)
        assert result is None

    def test_feeds_fresh_error_back_each_round(self):
        """The prompt for round 2 should reflect round 2's (new) candidate,
        not round 1's original string."""
        prompts = []

        def fake_llm(system, prompt):
            prompts.append(prompt)
            if len(prompts) == 1:
                return '{"smiles": "c1ccccc1("}'
            return '{"smiles": "c1ccccc1"}'

        result = correct_invalid_smiles("c1ccccc1)", fake_llm, max_rounds=3)
        assert result == "c1ccccc1"
        assert len(prompts) == 2
        assert "c1ccccc1)" in prompts[0]
        assert "c1ccccc1(" in prompts[1]

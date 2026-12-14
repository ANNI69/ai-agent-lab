"""Eval harness tests: dataset integrity, verdict parsing, aggregation."""

import json

from evals.run_eval import aggregate, load_dataset, parse_verdict


def test_dataset_shape():
    dataset = load_dataset()
    assert len(dataset) == 20
    ids = [d["id"] for d in dataset]
    assert len(set(ids)) == 20
    answerable = [d for d in dataset if d["answerable"]]
    unanswerable = [d for d in dataset if not d["answerable"]]
    assert len(answerable) == 14
    assert len(unanswerable) == 6
    assert all(d["expected"] == "abstain" for d in unanswerable)
    assert all(d["expected"] != "abstain" for d in answerable)


def test_parse_verdict_plain_and_fenced():
    plain = parse_verdict('{"grounded": true, "correct": false, "abstained": false, "note": "x"}')
    assert plain["grounded"] is True and plain["correct"] is False
    fenced = parse_verdict(
        '```json\n{"grounded": false, "correct": true, "abstained": true, "note": "ok"}\n```'
    )
    assert fenced["abstained"] is True


def test_aggregate_metrics():
    rows = [
        {"answerable": True, "grounded": True, "correct": True},
        {"answerable": True, "grounded": False, "correct": False},
        {"answerable": False, "grounded": True, "correct": True},
    ]
    metrics = aggregate(rows)
    assert metrics["cases"] == 3
    assert metrics["grounded_rate"] == 0.667
    assert metrics["answer_accuracy"] == 0.5
    assert metrics["abstention_accuracy"] == 1.0


def test_aggregate_with_only_one_kind_of_question():
    rows = [{"answerable": True, "grounded": True, "correct": True}]
    metrics = aggregate(rows)
    assert metrics["grounded_rate"] == 1.0
    assert metrics["answer_accuracy"] == 1.0
    assert metrics["abstention_accuracy"] == 0.0


def test_results_file_is_valid_json_when_present():
    from pathlib import Path

    results = Path(__file__).parent.parent / "evals" / "results" / "results.json"
    if results.exists():
        payload = json.loads(results.read_text())
        assert "summary" in payload and "rows" in payload

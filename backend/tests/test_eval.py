from pathlib import Path

import pytest

from laboral.eval import run as evaluation
from laboral.llm.base import ToolCall
from laboral.llm.offline import ScriptedProvider, ScriptedTurn

DATASET = Path(__file__).parent / "fixtures" / "dataset.yaml"


def test_metrics():
    ranked = ["A", "B", "C", "D"]
    assert evaluation.recall_at(ranked, ["C", "Z"], 3) == 0.5
    assert evaluation.reciprocal_rank(ranked, ["C"]) == pytest.approx(1 / 3)
    assert evaluation.reciprocal_rank(ranked, ["Z"]) == 0
    assert evaluation.ndcg_at(ranked, ["A"], 10) == 1
    assert evaluation.ndcg_at(ranked, ["B"], 10) == pytest.approx(0.6309, rel=1e-3)
    assert evaluation.ndcg_at(ranked, [], 10) == 0


def test_load_dataset():
    items = evaluation.load_dataset(DATASET)
    assert [i.kind for i in items] == [
        "concept",
        "article",
        "concept",
        "calculation",
        "out_of_scope",
    ]


async def test_retrieval_eval(database, embedder, tmp_path):
    output = tmp_path / "retrieval.json"
    report = await evaluation.retrieval_eval(DATASET, output, embedder)
    assert report["questions"] == 4
    assert set(report["strategies"]) == {"vector", "fulltext", "hybrid", "vector_exact"}
    assert report["strategies"]["hybrid"]["recall@10"] == 1.0
    assert output.exists()
    table = evaluation.format_retrieval(report)
    assert "| hybrid |" in table


async def test_agent_eval_with_offline_provider(database, tmp_path):
    report = await evaluation.agent_eval(DATASET, tmp_path / "agent.json", limit=None, judge=False)
    summary = report["summary"]
    assert report["provider"] == "offline"
    assert report["questions"] == 5
    assert summary["errors"] == 0
    assert summary["tool_selection"] == 0.0  # the offline mode never calculates
    assert summary["amount_accuracy"] == 0.0
    assert summary["citation_recall"] is not None
    assert "| citation_recall |" in evaluation.format_agent(report)


async def test_agent_eval_with_judge(database, tmp_path, monkeypatch):
    turns = [
        ScriptedTurn(
            tool_calls=[
                ToolCall(
                    "c1",
                    "calculate_severance",
                    {
                        "monthly_salary": 2500000,
                        "start_date": "2023-09-01",
                        "end_date": "2025-11-30",
                    },
                )
            ]
        ),
        ScriptedTurn(text="Te deben $4.583.333 [CST-64]."),
        ScriptedTurn(text='Veredicto: {"faithful": true, "unsupported": []}'),
    ]
    monkeypatch.setattr(evaluation, "build_provider", lambda settings: ScriptedProvider(turns))
    monkeypatch.setattr(evaluation, "load_dataset", lambda path: [evaluation.EvalItem(**ITEM)])
    report = await evaluation.agent_eval(DATASET, tmp_path / "agent.json")
    row = report["per_question"][0]
    assert row["amount_correct"] is True
    assert row["tool_used"] is True
    assert row["citation_recall"] == 1.0
    assert row["judge"] == {"faithful": True, "unsupported": []}
    assert report["summary"]["faithfulness"] == 1.0


ITEM = {
    "id": "x",
    "question": "¿Cuánto me deben?",
    "kind": "calculation",
    "expected": ["CST-64"],
    "expected_tool": "calculate_severance",
    "expected_amount": 4583333,
}


async def test_judge_handles_garbage():
    judge = ScriptedProvider([ScriptedTurn(text="no sé")])
    verdict = await evaluation.judge_faithfulness(judge, "q", ["fuente"], "respuesta")
    assert verdict["faithful"] is None

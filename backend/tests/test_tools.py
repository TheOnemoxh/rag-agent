import json

import pytest

from laboral.tools.registry import TOOLS, ToolContext, run_tool


@pytest.fixture
def ctx(session, embedder):
    return ToolContext(session, embedder, top_k=4)


async def test_search_law_returns_citable_ids(ctx):
    out = await run_tool(ctx, "search_law", {"query": "indemnización despido sin justa causa"})
    payload = json.loads(out.content)
    assert not out.is_error
    assert payload["results"][0]["id"] == "CST-64"
    assert out.sources[0] == "CST-64"
    assert len(out.data["results"][0]["text"]) <= 280
    assert out.data["results"][0]["url"].endswith("#64")


async def test_search_law_without_results(ctx):
    out = await run_tool(ctx, "search_law", {"query": "qqqq zzzz"})
    # the hashing vectors still return neighbours; an empty corpus filter returns nothing
    assert not out.is_error


async def test_get_article(ctx):
    out = await run_tool(ctx, "get_article", {"number": "23"})
    payload = json.loads(out.content)
    assert payload["id"] == "CST-23"
    assert payload["notes"]
    missing = await run_tool(ctx, "get_article", {"number": "9999"})
    assert missing.is_error


async def test_settlement_tool(ctx):
    out = await run_tool(
        ctx,
        "calculate_settlement",
        {"monthly_salary": 1423500, "start_date": "2025-03-01", "end_date": "2025-08-15"},
    )
    assert not out.is_error
    assert out.data["total"] == "1314187"
    assert "CST-249" in out.sources


async def test_severance_tool(ctx):
    out = await run_tool(
        ctx,
        "calculate_severance",
        {"monthly_salary": 2500000, "start_date": "2023-09-01", "end_date": "2025-11-30"},
    )
    assert out.data["amount"] == "4583333"
    assert out.sources == ["CST-64"]


async def test_business_days_tool(ctx):
    between = await run_tool(
        ctx, "count_business_days", {"start_date": "2026-01-12", "end_date": "2026-01-18"}
    )
    assert between.data["business_days"] == 4
    added = await run_tool(ctx, "count_business_days", {"start_date": "2026-01-09", "add_days": 1})
    assert added.data["result_date"] == "2026-01-13"
    neither = await run_tool(ctx, "count_business_days", {"start_date": "2026-01-09"})
    assert neither.is_error
    # Huge ranges would walk millions of days: bounded to ten years and 1900-2100.
    huge = await run_tool(
        ctx, "count_business_days", {"start_date": "1900-01-01", "end_date": "2100-12-31"}
    )
    assert huge.is_error
    far = await run_tool(ctx, "count_business_days", {"start_date": "0001-01-01", "add_days": 1})
    assert far.is_error


async def test_wage_tool(ctx):
    out = await run_tool(ctx, "wage_parameters", {"year": 2025})
    assert out.data["minimum_wage"] == "1423500"
    assert (await run_tool(ctx, "wage_parameters", {"year": 1999})).is_error


async def test_invalid_arguments_and_unknown_tools(ctx):
    bad = await run_tool(ctx, "calculate_settlement", {"monthly_salary": -5})
    assert bad.is_error
    assert "argumentos inválidos" in bad.content
    extra = await run_tool(ctx, "search_law", {"query": "cesantías", "drop_tables": True})
    assert extra.is_error
    assert (await run_tool(ctx, "rm_rf", {})).is_error
    assert (await run_tool(ctx, "search_law", "not a dict")).is_error
    logic = await run_tool(
        ctx,
        "calculate_severance",
        {
            "monthly_salary": 1,
            "start_date": "2025-01-01",
            "end_date": "2025-02-01",
            "contract_type": "fijo",
        },
    )
    assert logic.is_error


def test_schemas_are_clean_json_schema():
    for tool in TOOLS.values():
        schema = tool.schema()
        assert schema["type"] == "object"
        assert schema.get("additionalProperties") is False
        assert "title" not in schema
        assert all("title" not in p for p in schema["properties"].values())

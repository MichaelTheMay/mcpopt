"""The description/eval firewall (plan §2.1, §5.5). These two tests are cited in the paper.

Claim being defended: eval tasks are never generated from tool descriptions, so the
optimization target cannot leak into the eval that scores it. Enforced structurally
(ToolSpecNoDesc has no description field) rather than by convention.
"""

from __future__ import annotations

import json

from mcpopt import prompts
from mcpopt.models import PROSE_SCHEMA_KEYS, ToolSpecNoDesc, strip_descriptions

SENTINEL = "SENTINELDESCRIPTIONTEXT"

SYNTHESIS_PROMPTS = ["backtranslate.v1", "roundtrip.v1"]
OPTIMIZER_PROMPTS = ["rewrite_pair.v1", "rewrite_single.v1"]


def test_stripped_spec_has_no_description_field_at_all(messy_specs) -> None:
    stripped = strip_descriptions(messy_specs[3])
    assert isinstance(stripped, ToolSpecNoDesc)
    assert "description" not in ToolSpecNoDesc.model_fields
    for p in stripped.params:
        assert "description" not in type(p).model_fields


def test_no_prose_survives_the_firewall_anywhere_in_the_payload(messy_specs) -> None:
    """Serialize the whole stripped spec and assert the sentinel is gone."""
    spec = messy_specs[3].model_copy(deep=True)
    spec.description = SENTINEL
    spec.params[0].description = SENTINEL
    for key in PROSE_SCHEMA_KEYS:
        spec.raw_schema["properties"]["widget"][key] = SENTINEL
    spec.raw_schema["properties"]["widget"]["properties"]["meta"]["description"] = SENTINEL

    blob = strip_descriptions(spec).model_dump_json()
    assert SENTINEL not in blob
    for key in PROSE_SCHEMA_KEYS:
        assert f'"{key}"' not in blob


def test_synthesis_prompts_never_receive_description_text(messy_specs) -> None:
    """Rendering a real synthesis prompt with a stripped spec cannot emit descriptions."""
    spec = messy_specs[1].model_copy(deep=True)
    spec.description = SENTINEL
    spec.params[0].description = SENTINEL
    stripped = strip_descriptions(spec)

    rendered = prompts.load("backtranslate.v1").render(
        schema_no_desc=stripped.model_dump_json(),
        tool=stripped.name,
        args=json.dumps({"query": "x"}),
        register="terse",
        implicit_arg="none",
    )
    assert SENTINEL not in rendered

    rendered_rt = prompts.load("roundtrip.v1").render(
        schemas_no_desc=json.dumps([stripped.model_dump()]),
        nl_task="find the open widgets",
    )
    assert SENTINEL not in rendered_rt


def test_rewriter_prompts_contain_no_eval_generation_templates() -> None:
    """The optimizer must not learn the shape of the eval it is scored against."""
    synthesis_text = " ".join(prompts.load(n).text.lower() for n in SYNTHESIS_PROMPTS)
    tells = [
        "simulating a user",
        "write the request the user typed",
        "never name the tool",
        "register",
    ]
    assert all(t in synthesis_text for t in tells), "test is stale: update the tells"

    for name in OPTIMIZER_PROMPTS:
        text = prompts.load(name).text.lower()
        for tell in tells:
            assert tell not in text, f"{name} leaks eval-generation template text: {tell!r}"


def test_prompts_are_hashed_for_provenance() -> None:
    prov = prompts.provenance(*SYNTHESIS_PROMPTS, *OPTIMIZER_PROMPTS)
    assert set(prov) == set(SYNTHESIS_PROMPTS) | set(OPTIMIZER_PROMPTS)
    assert all(len(h) == 64 for h in prov.values())
    assert len(set(prov.values())) == len(prov), "distinct prompts must hash distinctly"


def test_all_prompt_artifacts_are_loadable() -> None:
    for name in prompts.available():
        assert prompts.load(name).text.strip()

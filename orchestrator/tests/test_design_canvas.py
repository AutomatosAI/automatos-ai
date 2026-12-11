"""Unit tests for the governed Design Canvas service and routes (IDEA-040 spike)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from services.design_canvas_service import (
    brand_kit_to_design_md,
    build_canvas_messages,
    extract_code_from_reply,
    format_comment_anchor,
    run_design_canvas_turn,
)


def test_brand_kit_to_design_md_formats_palette_fonts_and_voice():
    kit = {
        "palette": {
            "paper": "#f8f7f4",
            "ink": "#18181b",
            "accent": "#c44a1a",
        },
        "heading_font": "Fraunces",
        "font_family": "Inter",
        "brand_voice": "Restrained, direct, engineering-first.",
    }
    md = brand_kit_to_design_md(kit, workspace_name="Automatos Bank")
    assert 'name: Automatos Bank' in md
    assert "- `accent`: #c44a1a" in md
    assert "- `heading`: Fraunces" in md
    assert "Restrained, direct, engineering-first." in md


def test_format_comment_anchor_builds_xml_block():
    anchor = {
        "selector": "#canvas-title",
        "path": ["div#root", "header", "h1#canvas-title"],
        "text": "Cluster War Room — Live Triage",
        "rect": {"x": 28, "y": 40, "width": 410, "height": 34},
        "computedStyles": {"color": "rgb(24, 24, 27)"},
    }
    block = format_comment_anchor(anchor)
    assert block.startswith("<comment-anchor>")
    assert "path: div#root > header > h1#canvas-title" in block
    assert 'text: "Cluster War Room — Live Triage"' in block
    assert "rect: x=28 y=40 w=410 h=34" in block
    assert block.endswith("</comment-anchor>")


def test_extract_code_from_reply_splits_prose_and_code():
    raw = (
        "Added a dark mode toggle in the header.\n\n"
        "```jsx\n"
        "function App() { return <div>Dark mode ready</div>; }\n"
        "```\n"
    )
    reply, code, changed = extract_code_from_reply(raw, "function App() { return <div/>; }", "App.jsx")
    assert reply == "Added a dark mode toggle in the header."
    assert "Dark mode ready" in code
    assert changed is True


@pytest.mark.asyncio
async def test_run_design_canvas_turn_uses_governed_llm_factory():
    captured_messages = []

    class FakeLLM:
        model = "claude-sonnet-4-6"

        async def generate_response(self, messages):
            captured_messages.extend(messages)
            return SimpleNamespace(
                content=(
                    "Tightened heading contrast and updated the pinned badge.\n\n"
                    "```jsx\n"
                    "function App() { return <h1 id='canvas-title'>Updated Title</h1>; }\n"
                    "```"
                ),
                model="claude-sonnet-4-6",
            )

    res = await run_design_canvas_turn(
        workspace_id="ws-1",
        message="Make the heading punchier",
        current_code="function App() { return <h1 id='canvas-title'>Old</h1>; }",
        file_path="App.jsx",
        pinned_anchor={"selector": "#canvas-title", "path": ["h1#canvas-title"], "text": "Old"},
        brand_md="# DESIGN.md\n- accent: #c44a1a",
        llm_factory=lambda: FakeLLM(),
    )

    assert res["used_llm"] is True
    assert res["changed"] is True
    assert res["model"] == "claude-sonnet-4-6"
    assert "Updated Title" in res["code"]
    assert "Tightened heading contrast" in res["reply"]
    assert any("<comment-anchor>" in m["content"] for m in captured_messages)
    assert any("DESIGN.md" in m["content"] for m in captured_messages)


def test_build_canvas_messages_includes_history_and_tweaks():
    msgs = build_canvas_messages(
        message="Increase radius",
        current_code="function App(){return null}",
        file_path="App.jsx",
        tweaks={"cardRadius": 14},
        history=[{"role": "user", "content": "Prior ask"}, {"role": "assistant", "content": "Done"}],
    )
    assert msgs[0]["role"] == "system"
    assert msgs[1]["content"] == "Prior ask"
    assert "cardRadius" in msgs[-1]["content"]

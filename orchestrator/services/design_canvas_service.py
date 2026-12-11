"""Governed Design Canvas chat service (IDEA-040 / EXP-008 spike).

Routes all canvas design-generation and pin-comment edit turns through Automatos's
governed LLM manager (``core.llm.create_llm_manager``) — never an embedded third-party
agent runtime — and injects the workspace's Brand Kit v2 as portable ``DESIGN.md``
context.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_CODE_BLOCK_RE = re.compile(
    r"```(?P<lang>jsx|tsx|html|htm|javascript|js)?\s*\n(?P<code>[\s\S]*?)```",
    re.IGNORECASE,
)

_SYSTEM_PROMPT = """You are Auto's Design Canvas engineer inside Automatos Studio.
You edit or generate live interactive prototypes (standalone JSX with `function App()` or complete HTML documents) that render inside a sandboxed preview iframe.

Rules:
1. Visual craft: crisp typography, restrained colour roles (off-white or deep dark canvas, near-black or crisp light text, one accent colour used sparingly), generous spacing, clear visual hierarchy, realistic domain copy (never lorem ipsum).
2. Sandbox compatibility:
   - For `.jsx` / `.tsx` files: write a self-contained React component `function App() { ... }` using `React.useState` / `React.useEffect` (globals `React` and `ReactDOM` are preloaded; do NOT write `import` or `export` statements).
   - Preserve any `/*EDITMODE-BEGIN*/{...}/*EDITMODE-END*/` `TWEAKS` JSON block and its `window.addEventListener('message', ...)` handler for `__update_tweaks` / `codesign:tweaks:apply` when present, and add sensible tweaks if creating a new JSX prototype.
   - For `.html` files: return a complete self-contained HTML document with inline `<style>` (never rely on external CDN `<script>` tags so enterprise/air-gapped installs work offline).
3. Regional edits: When a `<comment-anchor>` is provided, make targeted changes to that pinned element and its immediate layout unless the user explicitly asks for a full redesign.
4. Response format:
   - Start with 1–3 concise sentences explaining what you changed.
   - Then provide the COMPLETE updated file inside a single fenced code block (` ```jsx ` for JSX files or ` ```html ` for HTML files). Never omit lines with `// ... rest of file`.
"""


def brand_kit_to_design_md(kit: Optional[Dict[str, Any]], workspace_name: str = "Workspace") -> str:
    """Render Automatos Brand Kit v2 fields as a portable Google DESIGN.md document."""
    safe_name = (workspace_name or "Workspace").strip() or "Workspace"
    if not kit or not isinstance(kit, dict):
        return (
            f"---\nversion: \"1.0\"\nname: {safe_name}\nsource: automatos:brand-kit\n---\n\n"
            "## Palette\n- No custom Brand Kit saved yet; use restrained neutral paper (`#f8f7f4`), "
            "ink (`#18181b`), and Automatos accent (`#c44a1a`).\n"
        )

    lines: List[str] = [
        "---",
        'version: "1.0"',
        f"name: {safe_name}",
        "source: automatos:brand-kit-v2",
        "---",
        "",
    ]

    palette = kit.get("palette") if isinstance(kit.get("palette"), dict) else {}
    color_rows: List[str] = []
    for role in ("paper", "ink", "primary", "secondary", "accent", "muted", "border"):
        val = palette.get(role) or kit.get(f"{role}_color") or kit.get(role)
        if isinstance(val, str) and val.strip():
            color_rows.append(f"- `{role}`: {val.strip()}")
    if color_rows:
        lines.append("## Color Palette")
        lines.extend(color_rows)
        lines.append("")

    type_rows: List[str] = []
    heading_font = kit.get("heading_font")
    body_font = kit.get("font_family")
    if isinstance(heading_font, str) and heading_font.strip():
        type_rows.append(f"- `heading`: {heading_font.strip()}")
    if isinstance(body_font, str) and body_font.strip():
        type_rows.append(f"- `body`: {body_font.strip()}")
    if type_rows:
        lines.append("## Typography")
        lines.extend(type_rows)
        lines.append("")

    voice = kit.get("brand_voice") or kit.get("tone")
    if isinstance(voice, str) and voice.strip():
        lines.append("## Voice & Tone")
        lines.append(voice.strip())
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def format_comment_anchor(anchor: Optional[Dict[str, Any]]) -> str:
    """Format a pinned DOM element selection into an agent-readable XML anchor block."""
    if not anchor or not isinstance(anchor, dict):
        return ""
    path_items = anchor.get("path") if isinstance(anchor.get("path"), list) else []
    selector = str(anchor.get("selector") or "").strip()
    dom_path = " > ".join(str(p) for p in path_items[-12:] if p) or selector
    if not dom_path:
        return ""

    parts = ["<comment-anchor>", f"path: {dom_path}"]
    text = str(anchor.get("text") or "").strip()
    if text:
        parts.append(f'text: "{text[:80]}"')
    rect = anchor.get("rect")
    if isinstance(rect, dict) and all(k in rect for k in ("x", "y", "width", "height")):
        parts.append(
            f"rect: x={int(rect['x'])} y={int(rect['y'])} "
            f"w={int(rect['width'])} h={int(rect['height'])}"
        )
    styles = anchor.get("computedStyles")
    if isinstance(styles, dict) and styles:
        style_pairs = [f"{k}={v}" for k, v in list(styles.items())[:8] if v]
        if style_pairs:
            parts.append("styles: " + "; ".join(style_pairs))
    parts.append("</comment-anchor>")
    return "\n".join(parts)


def extract_code_from_reply(
    reply_text: str,
    current_code: str,
    file_path: str,
) -> Tuple[str, str, bool]:
    """Split prose reply from the fenced updated code block.

    Returns ``(clean_reply, updated_code, changed)``.
    """
    if not reply_text:
        return "No response received from model.", current_code, False

    matches = list(_CODE_BLOCK_RE.finditer(reply_text))
    if not matches:
        return reply_text.strip(), current_code, False

    # Prefer the largest fenced block (the full updated prototype)
    best = max(matches, key=lambda m: len(m.group("code")))
    extracted = best.group("code").strip()
    if not extracted:
        return reply_text.strip(), current_code, False

    prose = (reply_text[: best.start()] + reply_text[best.end() :]).strip()
    if not prose:
        prose = f"Updated `{file_path}` on the live canvas."
    changed = extracted != current_code.strip()
    return prose, extracted, changed


def build_canvas_messages(
    *,
    message: str,
    current_code: str,
    file_path: str,
    pinned_anchor: Optional[Dict[str, Any]] = None,
    tweaks: Optional[Dict[str, Any]] = None,
    brand_md: Optional[str] = None,
    history: Optional[List[Dict[str, str]]] = None,
) -> List[Dict[str, str]]:
    """Build chat messages for the governed LLM call."""
    system_parts = [_SYSTEM_PROMPT]
    if brand_md and brand_md.strip():
        system_parts.append(f"Workspace DESIGN.md (Brand Kit):\n{brand_md.strip()}")

    messages: List[Dict[str, str]] = [{"role": "system", "content": "\n\n".join(system_parts)}]

    if history:
        for turn in history[-8:]:
            role = turn.get("role")
            content = (turn.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content[:2000]})

    lang = "html" if file_path.lower().endswith((".html", ".htm")) else "jsx"
    user_sections = [
        f"Active file: `{file_path}`",
        f"Current canvas source:\n```{lang}\n{current_code}\n```",
    ]
    if tweaks:
        user_sections.append(f"Current live TWEAKS values: {tweaks}")
    anchor_block = format_comment_anchor(pinned_anchor)
    if anchor_block:
        user_sections.append(f"Pinned element selected by user:\n{anchor_block}")
    user_sections.append(f"User request:\n{message.strip()}")

    messages.append({"role": "user", "content": "\n\n".join(user_sections)})
    return messages


async def run_design_canvas_turn(
    *,
    workspace_id: Any,
    message: str,
    current_code: str,
    file_path: str,
    pinned_anchor: Optional[Dict[str, Any]] = None,
    tweaks: Optional[Dict[str, Any]] = None,
    brand_md: Optional[str] = None,
    history: Optional[List[Dict[str, str]]] = None,
    llm_factory: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Execute one governed Design Canvas chat turn via Automatos's LLM plane."""
    messages = build_canvas_messages(
        message=message,
        current_code=current_code,
        file_path=file_path,
        pinned_anchor=pinned_anchor,
        tweaks=tweaks,
        brand_md=brand_md,
        history=history,
    )

    try:
        if llm_factory is not None:
            llm = llm_factory()
        else:
            from core.llm import create_llm_manager

            llm = create_llm_manager(
                service_name="design_canvas",
                workspace_id=workspace_id,
                request_type="design_canvas",
            )
        response = await llm.generate_response(messages)
        raw_content = (getattr(response, "content", None) or "").strip()
        model_name = getattr(response, "model", None) or getattr(llm, "model", None)
        if not raw_content:
            return {
                "reply": "The model returned an empty response. Your current canvas was left unchanged.",
                "code": current_code,
                "file_path": file_path,
                "changed": False,
                "used_llm": True,
                "model": str(model_name) if model_name else None,
                "note": "empty_response",
            }
        reply, updated_code, changed = extract_code_from_reply(raw_content, current_code, file_path)
        return {
            "reply": reply,
            "code": updated_code,
            "file_path": file_path,
            "changed": changed,
            "used_llm": True,
            "model": str(model_name) if model_name else None,
            "note": None,
        }
    except Exception as exc:
        logger.warning("[design-canvas] Governed LLM call failed: %s", exc, exc_info=True)
        return {
            "reply": (
                "Could not reach a configured model provider for this workspace. "
                "Check your provider settings (or edit the Code/Tweaks drawer directly). "
                f"Detail: {exc}"
            ),
            "code": current_code,
            "file_path": file_path,
            "changed": False,
            "used_llm": False,
            "model": None,
            "note": "llm_unavailable",
        }

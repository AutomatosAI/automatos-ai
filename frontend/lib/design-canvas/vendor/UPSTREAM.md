# Upstream Vendor Record — Open CoDesign Runtime (IDEA-040 / EXP-008 Spike)

- **Repository:** `https://github.com/OpenCoworkAI/open-codesign`
- **Pinned Commit:** `8895609c92847365aae88983b121415430072366` (8 Dec 2026)
- **License:** MIT (see `LICENSE-OPEN-CODESIGN.txt` and `NOTICE-OPEN-CODESIGN.txt`)
- **Extracted Package:** `packages/runtime` (with internal `@open-codesign/shared` helpers)
- **Excluded Intentionally:**
  - `apps/desktop` (Electron 42 + React 19 + Tailwind 4) — dropped to preserve Automatos's one-Studio architecture (`IDEA-014`).
  - `packages/providers` and `packages/core` agent loop (`@earendil-works/pi-ai`) — dropped so 100% of LLM calls run through Automatos's governed `create_llm_manager` (`PRD-284`, `IDEA-033`).

## Security & Isolation Invariants

- Preview iframes MUST render with `sandbox="allow-scripts"` only (never `allow-same-origin`).
- All LLM generation and edits go through Automatos's authenticated `/api/design-canvas/chat` endpoint (`create_llm_manager`).
- Future PPTX/PDF export workers must force `injectTailwind: false` (no CDN fetches in VPC/air-gapped installs) and default `renderMode: 'native'`.

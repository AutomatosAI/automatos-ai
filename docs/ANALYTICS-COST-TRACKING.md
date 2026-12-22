# Analytics cost tracking — what `llm_usage` records and how the page reads it

*2026-09-09. Applies to both editions; written for the local edition, where one
operator runs API keys (paid), free trial routes (NVIDIA) and their own Claude
Code subscription side by side and needs to see what each did and cost.*

## One row per call

Every call to a model API, an embeddings API, a rerank API, and every Claude
Code session turn writes one row to `llm_usage` (`core/llm/usage_tracker.py`).
Nothing is exempt: a free call is recorded at $0, a subscription session at $0
with its tokens, an errored call with `status='error'` and zero tokens.

| Column | Meaning |
|---|---|
| `provider` | The **serving provider slug**: a registry API (`openrouter`, `nvidia`, `anthropic`, `openai`, `cohere`…) or a session runtime (`claude_code`, `codex`). Never a vendor name. |
| `model_id` | The model as the provider names it (`moonshotai/kimi-k3`, `claude-fable-5`). |
| `tier` | The provider's registry **kind** — `direct`, `aggregator`, `hosted_open` — or `subscription`. |
| `request_type` | The **lane** that spent: `chat`, `board_task`, `mission`, `heartbeat`, `scheduled_task`, `session`, `embedding`, `rerank`, `recipe`, `watch`, `planner`, `verifier`, `digest`, `memory_distill`… |
| `execution_id` | `<kind>:<id>` of the thing that spent — `mission:<run>`, `board_task:<ticket>`, `chat:<conversation>`, `session:<session_id>`. |
| `input_tokens` | The **full prompt** (fresh + cached + written) on every provider. |
| `cache_read_tokens` / `cache_write_tokens` | The prompt-cache breakdown of `input_tokens`. |
| `total_cost` | Priced per **route** (provider × model). A provider-reported figure (OpenRouter returns the credits charged) wins over any estimate. |
| `is_byok` | The call ran on the user's own key or plan (sessions are always `true`). |

**Billing** is derived, not stored: `metered` (a paid API), `free` (the
registry marks the provider free — NVIDIA's trial), `subscription` (a session
runtime). `describe_usage_provider()` in `core/llm/providers.py` is the one
place that turns a slug into its label, kind and billing.

## Attribution: the lane, task-locally

`core/llm/usage_context.py` carries `request_type` / `execution_id` /
`agent_id` on a `ContextVar`. `AgentFactory.execute_with_prompt` opens a scope
from its `context` (`source`, `task_id`, `mission_id`…), the chat turn opens
`chat:<id>`, and every `LLMManager` used inside — the agent's, a helper's, an
embedding — books to that scope. Two runs of the same agent at once never
overwrite each other (the old per-manager dict did).

## Pricing fallbacks (never a silent $0 on a paid route)

1. the route row in `llm_models` (`serving_provider`, `model_id`);
2. any `llm_models` row for the id × the registry's price multiplier;
3. the OpenRouter catalogue cache;
4. the static estimate map — only when a key actually matches the model;
5. else $0, logged at INFO with the route so the gap is visible.

A free provider's multiplier (0) and a subscription's `cost_override=(0, 0)`
short-circuit all of it. Cache reads/writes are re-priced at the vendor's
published multipliers (Anthropic 0.1× / 1.25×, OpenAI 0.5×).

## Prompt caching on the OpenRouter route (2026-09-16)

An Anthropic model reached through OpenRouter (`anthropic/…`) now gets the
PRD-201 breakpoint the native Anthropic client already had: the first system
message is sent as content parts with one `cache_control` marker on the
assembler's stable prefix (identity, skills, platform actions — the
`cache_prefix` hint the chat lane and the agent factory stamp on the system
message, stripped before the request leaves), and the request carries a
top-level `cache_control` so OpenRouter places the automatic breakpoint on the
growing conversation tail. Tools render before system, so the marker caches
tools + stable system together. Within a tool-loop turn every step after the
first reads that prefix at ~0.1x instead of paying full price; the write costs
1.25x once (2x on the 1-hour TTL, `PROMPT_CACHE_TTL_1H=on`). Cross-turn reuse
needs the tool list to be byte-stable between turns — today the semantic
narrowing changes it, so the prefix is rewritten per turn (a single-shot turn
therefore pays the write premium on the cached part and reads nothing back).
`llm_usage.cache_read_tokens` / `cache_write_tokens` (OpenRouter reports both)
are the measurement.

The chat lane's turn cost governor (`model_policy.turn_cost_ceiling_usd`)
books each call at the provider's reported cost when there is one
(`core/llm/turn_cost.py`), the route estimate otherwise; the `LLM_CALL` audit
line does the same and says which (`cost_source=reported|estimate`). The
static map (`_MODEL_COST_ENTRIES`) is ordered longest-key-first so a
`-mini` model is never priced as its parent.

Resolved (2026-09-16): every OpenRouter row from 2026-09-09 to this fix
recorded exactly 2.0x what OpenRouter charged. The client summed `usage.cost`
and `usage.cost_details.upstream_inference_cost`; OpenRouter documents the
latter as null except on BYOK requests, but a plain request returns it EQUAL
to `cost` (raw block captured: `cost 4.6e-06, is_byok false,
upstream_inference_cost 4.6e-06`), and OpenRouter's own key endpoint put the
day at $5.91 against $11.81 in the table. The upstream figure is now added
only when `usage.is_byok` is true. Rows written before the fix carry double
the true cost; halving `input_cost`/`output_cost`/`total_cost` on
`provider='openrouter'` rows from 2026-09-09 up to the deploy is the one-off
data correction, Gerard's call.

## Sessions (Claude Code)

The host reads the transcript's per-model token totals (`transcript.py`) and
reports the **delta** for the turn: a snapshot at `SessionStart` for a resumed
ticket session, at launch for a Runtime Canvas terminal (`usage_before`), so a
`--resume` never re-books earlier turns. The backend books them in
`cli_host_service.book_session_usage` from `apply_result` (ticket runs,
lane `board_task`) and `TerminalClosed` (interactive, lane `session`).
Host contract 0.5.0.

## What the work cost (PRD-307 Wave 3, 2026-12-22)

`services/llm_usage/work_cost.py` places each of these rows on the ticket, Mission or Playbook run its `execution_id`
names, and sums the spend by what came of that work: finished, failed, stopped (cancelled or closed), open, and other
(chats, check-ins, terminal sessions, planning a Mission, embeddings, work deleted since). The five add up to the page's total cost. The cost of
one finished piece of work is everything spent on the work that ended, divided by the pieces that finished; a piece
run on a subscription alone has no dollar figure and is left out of the average. `GET /api/kpi/roi-summary` and
`platform_get_cost_breakdown` with `group_by: work` give the same figures. The rules are in PRD-307 §11.

## What the page must never do again

- sum the OpenRouter activity-sync rows (`request_type='activity_sync'`) with
  the per-call rows — they are OpenRouter's own daily report, kept for
  reconciliation and excluded from every aggregate (`_calls()` in
  `api/llm_analytics.py`);
- read the cumulative `Agent.model_usage_stats` blob for a period view — the
  Agents and LLM & Costs tabs use `/api/analytics/llm/usage?group_by=agent`
  for the selected period;
- answer a failed read with $0 or an empty list — the `/api/kpi` routes answer 500 with one fixed sentence, and the
  page says the figures did not load;
- merge the same vendor model served by two providers into one line — every
  chart, table and projection is keyed by route (`<model>@<provider>`).

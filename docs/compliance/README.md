# Compliance

Governance and compliance documentation for the Automatos AI platform. Staged in
PRD-181 (Wave 11) on top of the merged enforcement substrate (Wave 4 policy plane
+ Wave 8 field provenance).

> **Guiding principle (OS review §13):** *do not add SOC 2 or EU-AI-Act tooling
> before the policy plane and audit log exist — compliance without the enforcement
> substrate is theatre.* Wave 11 builds the substrate (audit completeness, approval
> coverage, GDPR export/erasure) as real code, and stages the EU-AI-Act layer as a
> **scaffold** with the formal write-up flagged as a fast-follow.

## What is real vs. scaffold

| Area | Status | Where |
|---|---|---|
| **Audit-log completeness (Art.12)** | **Real** | `orchestrator/modules/policy/audit_handler.py`, `orchestrator/core/workspaces/audit.py` (`audit_logs`). Every tool call + policy verdict, per tenant. |
| **Audit log signed, sealed and checked (PRD-313)** | **Real** | [`AUDIT-LOG.md`](./AUDIT-LOG.md): the signing key, the check and the anchor. `orchestrator/services/audit_check.py`, `POST /api/v1/governance/audit/verify`. |
| **Approval + budget coverage (F060)** | **Real** | `orchestrator/core/models/approval_grants.py`, `orchestrator/services/board_approval.py`, `orchestrator/services/budget_ceiling.py`, `orchestrator/api/approval_grants.py`. Board tasks + playbook runs, durable/revocable/expiring grants + a dollar ceiling. |
| **GDPR export** | **Real** | `orchestrator/services/gdpr_service.py` (`export_workspace`), `GET /api/v1/gdpr/export`, format `automatos.gdpr.export/v2`. SQL + Qdrant field + durable memory, and the workspace's allow-listed settings (brand kit, Orchestrator block, voice, push). Credentials, API keys and connections are never in it, nor any secret column (the PRD-273 table map, `orchestrator/services/workspace_move/table_map.py`). |
| **GDPR erasure with derived-data cascade** | **Real** | `gdpr_service.erase_workspace` / `erase_data_subject`, `POST /api/v1/gdpr/erase`, `/erase-subject`. Cascades to SQL (+ S3 objects + learned edges), Qdrant field memory, mem0. |
| **EU-AI-Act Art.14 oversight → approval cards** | **Real (mapping)** | `orchestrator/modules/policy/ai_act.py`; the card reads the risk tier + rationale. |
| **EU-AI-Act Annex-IV technical file** | **Scaffold** | [`EU-AI-ACT-ANNEX-IV.md`](./EU-AI-ACT-ANNEX-IV.md) — sections mapped to real components; formal write-up is a **flagged fast-follow**. |
| **Formal risk-classification (is the system high-risk?)** | **Fast-follow** | Not done. See the Annex-IV §5 and its checklist. |
| **EU-AI-Act Art.50(2) detection** | **Real (route and record)** | [`DETECTION.md`](./DETECTION.md): the public `/verify` page and `GET /api/public/provenance/{sha256}` over `content_provenance` (PRD-264 EUAI-10). Rows are written by the marking stories (EUAI-09, EUAI-06b). |
| **EU-AI-Act Art.50 provider vs. deployer guide** | **Guide (describes PRD-264)** | [`ARTICLE-50.md`](./ARTICLE-50.md): surface by surface, what Automatos provides (notices, marks, the detection route) and what the deployer does (PRD-264 EUAI-12). Each part is live only once its story is merged and deployed. |
| **EU-AI-Act Art.50(2) Code of Practice gap analysis** | **Analysis (not a signatory, D12)** | [`ARTICLE-50-GAP-ANALYSIS.md`](./ARTICLE-50-GAP-ANALYSIS.md): each Code commitment, what Automatos does and doesn't, the watermark gap (D11), revisited after Web Summit (PRD-264 EUAI-14). |

## Known GDPR gaps (documented, not silently skipped)

Subject-level erasure is implemented where a data-subject tag exists. **PRD-196 S6**
added the `subject_id` data-subject tag to **Qdrant field memory** and the
**in-process durable memory store** (the PRD-187 un-split replacement for the retired
mem0 fork) at write time, so a subject erase now does a **real filter-delete**
(`workspace_id AND subject_id`, fail-closed) in both — reported as deleted counts in
`erase_data_subject(...)["derived"]`. What remains documented, never hidden:

- **SQL** — workspace-scoped, not subject-scoped (per-table subject resolution is
  domain-specific, e.g. a Shopify customer id, and belongs to the Shopify redact
  handler). Still a `# GDPR-GAP:` marker and an `erase_data_subject(...)["gaps"]` entry.
- **Untagged history** — the subject tag is additive (no backfill — there is no
  identity to backfill from), so field/durable rows written *before* the tag existed
  carry no `subject_id` and stay reachable only by workspace-level erasure. Reported
  as `erase_data_subject(...)["untagged_history"]`, never claimed erased.

Workspace-level erasure fully covers every store. Subject tags flow from the chat
distill path today (`user:{users.id}` — the internal id, never a Clerk string); the
widget-shopper and channel-peer producers are reserved and wired when those lanes'
memory writes go live.

## Scope boundary — Shopify

Platform-side GDPR erasure of Shopify-**derived** data (customer data promoted
into field/graph/vectors/durable memory) is **in scope** and handled by the
entrypoints above. The sibling `automatos-shopify` Remix GDPR webhook handlers
(`customers/redact`, `customers/data_request`, `shop/redact`) are **out of scope**
for this repo — they call `gdpr_service.erase_data_subject(...)` /
`export_workspace(...)` and are flagged for a dedicated Shopify-pod session.

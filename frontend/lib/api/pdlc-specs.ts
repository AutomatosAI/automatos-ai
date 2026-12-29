/**
 * PRD-325 Wave 1 — Typed API client for Living Specs (`living_spec@1`) and
 * Progressive-Disclosure Context Packets (`context_packet@1`).
 * All calls flow through `apiClient` (never raw `fetch`).
 */
import { apiClient } from '@/lib/api-client'
import type { PdlcRiskTier } from './pdlc'

export type PdlcCeremonyTier = 'L0' | 'L1' | 'L2'

export interface PdlcLivingSpecRequirement {
  readonly id: string
  readonly statement: string
  readonly status: string
  readonly source_question_id?: string | null
  readonly rationale?: string | null
  readonly has_own_words?: boolean
  readonly origin_version?: number
}

export interface PdlcLivingSpecAcceptanceCriterion {
  readonly id: string
  readonly req_ids: readonly string[]
  readonly statement: string
  readonly verification_kind?: string | null
  readonly testable?: boolean
  readonly status: string
  readonly origin_version?: number
}

export interface PdlcTraceabilityRow {
  readonly req_id: string
  readonly ac_id: string | null
  readonly statement?: string
  readonly verifier_status?: string | null
  readonly review_status?: string | null
  readonly findings_count?: number
  readonly evidence?: string | null
}

export interface PdlcLivingSpecTraceability {
  readonly ok?: boolean
  readonly orphan_reqs?: readonly string[]
  readonly orphan_acs?: readonly string[]
  readonly dangling_req_ids?: readonly string[]
  readonly matrix?: readonly PdlcTraceabilityRow[]
  readonly rows?: readonly PdlcTraceabilityRow[]
}

export interface PdlcChangeProofSpec {
  readonly spec_id?: string | null
  readonly version?: number | null
  readonly digest_sha256?: string | null
  readonly ceremony_tier?: PdlcCeremonyTier | string | null
  readonly risk_tier?: PdlcRiskTier | string | null
  readonly requirements?: readonly PdlcLivingSpecRequirement[] | null
  readonly acceptance_criteria?: readonly PdlcLivingSpecAcceptanceCriterion[] | null
  readonly traceability?: PdlcLivingSpecTraceability | null
  readonly deliverable_id?: string | null
  readonly title?: string | null
  readonly l0_bypass?: boolean
  readonly digest_valid?: boolean
}

export interface PdlcLivingSpecDetail extends PdlcChangeProofSpec {
  readonly schema_version?: string
  readonly ticket_id?: number | string | null
  readonly repo?: string | null
  readonly base_branch?: string | null
  readonly task_branch?: string | null
  readonly guardrails?: readonly string[]
  readonly out_of_scope?: readonly string[]
  readonly markdown?: string | null
}

export interface PdlcContextManifestEntry {
  readonly id?: string
  readonly item_id?: string
  readonly tier?: string
  readonly path?: string
  readonly tokens?: number
  readonly kept_tokens?: number
  readonly original_tokens?: number
  readonly reason?: string | null
}

export interface PdlcContextManifest {
  readonly step_id?: string | null
  readonly packet_sha256?: string | null
  readonly total_tokens?: number | null
  readonly token_budget?: number | null
  readonly budget_by_tier?: Readonly<Record<string, number>> | null
  readonly included_count?: number | null
  readonly truncated_count?: number | null
  readonly excluded_count?: number | null
  readonly tokenizer?: string | null
  readonly included?: readonly PdlcContextManifestEntry[]
  readonly truncated?: readonly PdlcContextManifestEntry[]
  readonly excluded?: readonly PdlcContextManifestEntry[]
  readonly mechanical_fanout_refs?: readonly string[]
}

export interface PdlcCompileSpecRequest {
  message_id: string
  card_id: string
  app_id?: string
  ticket_id?: number | string
  commit_to_repo?: boolean
}

export interface PdlcAmendSpecRequest {
  reason: string
  risk_tier?: PdlcRiskTier
  add_requirements?: readonly (string | Readonly<Record<string, unknown>>)[]
  add_acceptance_criteria?: readonly (string | Readonly<Record<string, unknown>>)[]
}

export interface PdlcContextPacketPreviewRequest {
  app_id: string
  touched_files: readonly string[]
  spec_id?: string
  budget_tokens?: number
}

const SPECS = '/api/v1/pdlc/specs'
const CONTEXT_PACKETS = '/api/v1/pdlc/context-packets'

export function getLivingSpec(deliverableId: string): Promise<PdlcLivingSpecDetail> {
  return apiClient.get<PdlcLivingSpecDetail>(`${SPECS}/${encodeURIComponent(deliverableId)}`)
}

export function compileLivingSpec(body: PdlcCompileSpecRequest): Promise<PdlcLivingSpecDetail> {
  return apiClient.post<PdlcLivingSpecDetail>(`${SPECS}/compile`, body)
}

export function amendLivingSpec(
  deliverableId: string,
  body: PdlcAmendSpecRequest,
): Promise<PdlcLivingSpecDetail> {
  return apiClient.post<PdlcLivingSpecDetail>(`${SPECS}/${encodeURIComponent(deliverableId)}/amend`, body)
}

export function previewContextPacket(
  body: PdlcContextPacketPreviewRequest,
): Promise<PdlcContextManifest> {
  return apiClient.post<PdlcContextManifest>(`${CONTEXT_PACKETS}/preview`, body)
}

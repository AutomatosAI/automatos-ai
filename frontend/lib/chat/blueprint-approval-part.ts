/**
 * PRD-326 Wave 2A (US-202, US-203): the `blueprint_approval@1` part, read off the wire with
 * strict validation as ./turn-parts.ts reads the other parts. Malformed parts are dropped cleanly.
 */
import { recordOf } from '@/lib/proactive/wire'
import type { TurnBlueprintApproval } from '@/types'

export const BLUEPRINT_APPROVAL_PART = 'blueprint_approval@1'

function optText(value: unknown, maxLen: number): string | null {
  return typeof value === 'string' && value.trim() !== '' ? value.trim().slice(0, maxLen) : null
}

function stringList(value: unknown, maxItems: number, maxLen: number): string[] | undefined {
  if (!Array.isArray(value)) return undefined
  return value
    .filter((item): item is string => typeof item === 'string' && item.trim() !== '')
    .map((item) => item.trim().slice(0, maxLen))
    .slice(0, maxItems)
}

function nonNegInt(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : undefined
}

function posInt(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isSafeInteger(value) && value > 0 ? value : undefined
}

function requiredTextFields(part: Record<string, unknown>) {
  const blueprint_id = optText(part.blueprint_id, 128)
  const app_id = optText(part.app_id, 128)
  const app_name = optText(part.app_name, 120)
  const trigger_event = optText(part.trigger_event, 120)
  const webhook_profile = optText(part.webhook_profile, 64)
  const connector_action = optText(part.connector_action, 160)
  const required_scope_tier = optText(part.required_scope_tier, 64)
  const prod_namespace = optText(part.prod_namespace, 120)
  const status = optText(part.status, 64)
  if (
    !blueprint_id || !app_id || !app_name || !trigger_event || !webhook_profile ||
    !connector_action || !required_scope_tier || !prod_namespace || !status
  ) {
    return undefined
  }
  return {
    blueprint_id, app_id, app_name, trigger_event, webhook_profile,
    connector_action, required_scope_tier, prod_namespace, status,
  }
}

/** Parse one `blueprint_approval@1` wire part; returns undefined if malformed. */
export function blueprintApprovalOfPart(value: unknown): TurnBlueprintApproval | undefined {
  const part = recordOf(value)
  if (!part) return undefined
  const isPart =
    part.type === BLUEPRINT_APPROVAL_PART ||
    (part.type === undefined && part.schema_version === BLUEPRINT_APPROVAL_PART)
  if (!isPart) return undefined

  const text = requiredTextFields(part)
  const llmTokens = nonNegInt(part.llm_tokens_at_runtime)
  const prodReplicas = posInt(part.prod_replicas)
  const redactFields = stringList(part.redact_fields, 24, 80)
  if (
    !text || llmTokens === undefined || prodReplicas === undefined || redactFields === undefined ||
    typeof part.connection_ready !== 'boolean' || typeof part.stg_verified !== 'boolean'
  ) {
    return undefined
  }

  return {
    schema_version: 'blueprint_approval@1',
    ...text,
    connection_ready: part.connection_ready,
    llm_tokens_at_runtime: llmTokens,
    redact_fields: redactFields,
    stg_verified: part.stg_verified,
    prod_replicas: prodReplicas,
    source_run_id: optText(part.source_run_id, 128),
    image_digest: optText(part.image_digest, 128),
    ...(typeof part.scorecard_verified === 'boolean' ? { scorecard_verified: part.scorecard_verified } : {}),
    approval_grant_id: posInt(part.approval_grant_id) ?? null,
    ...(typeof part.connect_app_needed === 'boolean' ? { connect_app_needed: part.connect_app_needed } : {}),
  }
}

/** The `blueprint_approval@1` card a list of parts holds: the last valid one, or undefined. */
export function blueprintApprovalOfParts(parts: readonly unknown[]): TurnBlueprintApproval | undefined {
  return parts
    .map(blueprintApprovalOfPart)
    .filter((card): card is TurnBlueprintApproval => card !== undefined)
    .at(-1)
}

/**
 * PRD-326 Wave 1 (US-104): the `change_timeline@1` part, read off the wire with checks
 * as ./turn-parts.ts reads the other parts. Malformed parts are dropped cleanly.
 */
import { recordOf } from '@/lib/proactive/wire'
import type {
  TurnChangeTimeline,
  TurnChangeTimelineStage,
  TurnChangeTimelineStageItem,
} from '@/types'

export const CHANGE_TIMELINE_PART = 'change_timeline@1'

const VALID_STAGE_STATUSES = new Set<TurnChangeTimelineStage['status']>([
  'completed',
  'in_progress',
  'action_required',
  'pending',
  'failed',
  'rolled_back',
])

const MAX_STAGE_ITEMS = 20

function optText(value: unknown, maxLen: number): string | null {
  return typeof value === 'string' && value.trim() !== '' ? value.trim().slice(0, maxLen) : null
}

/** Allow only same-origin relative paths (blocking `//` and `/\`) or `https:` URLs. */
export function safeHref(value: unknown): string | null {
  const raw = optText(value, 512)
  if (!raw || /[\u0000-\u001f\u007f]/.test(raw)) return null
  if (raw.startsWith('/') && !raw.startsWith('//') && !raw.startsWith('/\\')) return raw
  try {
    const parsed = new URL(raw)
    return parsed.protocol === 'https:' ? parsed.toString() : null
  } catch {
    return null
  }
}

function stageItemOf(value: unknown): TurnChangeTimelineStageItem | undefined {
  const rec = recordOf(value)
  if (!rec) return undefined
  const id = optText(rec.id, 128)
  const title = optText(rec.title, 200)
  if (!id || !title) return undefined
  const kind = optText(rec.kind, 64)
  const status = optText(rec.status, 64)
  return {
    id,
    title,
    ...(kind ? { kind } : {}),
    ...(status ? { status } : {}),
    href: safeHref(rec.href),
  }
}

function stageOf(value: unknown): TurnChangeTimelineStage | undefined {
  const rec = recordOf(value)
  if (!rec) return undefined
  const key = optText(rec.key, 64)
  const label = optText(rec.label, 120)
  const status = typeof rec.status === 'string' && VALID_STAGE_STATUSES.has(rec.status as TurnChangeTimelineStage['status'])
    ? (rec.status as TurnChangeTimelineStage['status'])
    : undefined
  if (!key || !label || !status) return undefined
  const items = Array.isArray(rec.items)
    ? rec.items
        .map(stageItemOf)
        .filter((item): item is TurnChangeTimelineStageItem => item !== undefined)
        .slice(0, MAX_STAGE_ITEMS)
    : undefined
  return {
    key,
    label,
    status,
    ref: optText(rec.ref, 160),
    href: safeHref(rec.href),
    environment: optText(rec.environment, 32),
    approval_grant_id: typeof rec.approval_grant_id === 'number' && Number.isSafeInteger(rec.approval_grant_id)
      ? rec.approval_grant_id
      : null,
    blueprint_id: optText(rec.blueprint_id, 64),
    count: typeof rec.count === 'number' && Number.isFinite(rec.count) ? rec.count : null,
    ...(items && items.length > 0 ? { items } : {}),
  }
}

function deployBridgeOf(value: unknown): TurnChangeTimeline['deploy_bridge'] {
  const rec = recordOf(value)
  if (!rec) return null
  return {
    mode: optText(rec.mode, 32),
    gitops_pr_url: safeHref(rec.gitops_pr_url),
    cluster_agent_id: optText(rec.cluster_agent_id, 64),
  }
}

function changeTimelineOfPart(value: unknown): TurnChangeTimeline | undefined {
  const part = recordOf(value)
  if (!part) return undefined
  const isPart = part.type === CHANGE_TIMELINE_PART || part.schema_version === CHANGE_TIMELINE_PART
  if (!isPart) return undefined
  const runId = optText(part.run_id, 128)
  const title = optText(part.title, 200)
  const overallStatus = optText(part.overall_status, 64)
  if (!runId || !title || !overallStatus || !Array.isArray(part.stages)) return undefined
  const stages = part.stages.map(stageOf).filter((s): s is TurnChangeTimelineStage => s !== undefined)
  if (stages.length === 0) return undefined
  return {
    schema_version: 'change_timeline@1',
    run_id: runId,
    app_id: optText(part.app_id, 128),
    app_name: optText(part.app_name, 120),
    title,
    overall_status: overallStatus,
    plain_english_summary: optText(part.plain_english_summary, 400) ?? '',
    stages,
    deploy_bridge: deployBridgeOf(part.deploy_bridge),
    updated_at: optText(part.updated_at, 64) ?? '',
  }
}

/** The `change_timeline@1` card a list of parts holds: the last valid one, or undefined. */
export function changeTimelineOfParts(parts: readonly unknown[]): TurnChangeTimeline | undefined {
  return parts
    .map(changeTimelineOfPart)
    .filter((card): card is TurnChangeTimeline => card !== undefined)
    .at(-1)
}

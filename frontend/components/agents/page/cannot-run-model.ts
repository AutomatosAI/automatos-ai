/**
 * PRD-291 §4.2 — why an agent cannot run, from the two reads that say so, and the status word it reads as.
 *
 * - Today's read: the agent list's `unavailable` sentence (`orchestrator/services/agent_availability.py`:
 *   the AI credit ran out, no CLI host is online). It has no one-press fix; its sentence says what to do.
 * - PRD-287 §4.7's read (`GET /api/models/agents/cannot-run`): no key, a refused key, a retired model, a
 *   model outside the limit, each with the server's sentence and, where there is one, a model to move to.
 *   A key reason also links to the provider's block under Settings → Models.
 *
 * An agent with any reason reads "Error" in the head and the list (D9: otherwise Active, or Paused for any
 * stored status that is not active).
 */
import { goToProviderFor, moveAgentToFix, moveToFix } from '@/components/settings/models/agents/agent-move-copy'
import { KEY_REASONS } from '@/components/settings/models/agents/agent-move-types'
import type { AgentCannotRun, CannotRunRead } from '@/components/settings/models/agents/agent-move-types'
import { canonicalProvider } from '@/lib/api/model-policy'
import { SETTINGS_MODELS_PATH, providerBlockAnchor } from '@/lib/settings/models-links'
import type { Workspace } from '@/components/workspace-provider'
import { STATUS_ACTIVE, STATUS_ERROR, STATUS_MODULE_PAUSED, STATUS_PAUSED } from './agent-page-copy'

/** The code of today's reason, which the list's answer carries as a sentence only. */
export const AVAILABILITY_CODE = 'unavailable'

export type CannotRunSource = 'availability' | 'model'

/** One press: move the agent to the model the read suggests (PRD-287's `to: "fix"`). */
export interface MoveFix {
  readonly kind: 'move'
  readonly label: string
  /** The words a screen reader hears: the agent, the model and the provider. */
  readonly ariaLabel: string
  readonly agentId: number
}

/** A link to where the cause is fixed. */
export interface LinkFix {
  readonly kind: 'link'
  readonly label: string
  readonly ariaLabel: string
  readonly href: string
}

export type CannotRunFix = MoveFix | LinkFix

export interface CannotRunReason {
  readonly source: CannotRunSource
  /** `unavailable` for today's read; PRD-287's reason code (an open set) for the other. */
  readonly code: string
  /** The server's own sentence. */
  readonly message: string
  readonly fixes: readonly CannotRunFix[]
}

/** Who is looking: whether they may change agents, and their workspace role (Auto's fix needs owner or admin). */
export interface FixPermission {
  readonly canEdit: boolean
  readonly role: Workspace['role'] | undefined
}

const MANAGE_ROLES: ReadonlySet<string> = new Set(['owner', 'admin'])

/** PRD-287 §4.7: a fix moves the agent, which needs `agents:update`; Auto's also needs `workspace:manage`. */
export function mayMoveAgent(entry: Pick<AgentCannotRun, 'is_auto'>, who: FixPermission): boolean {
  if (!who.canEdit) return false
  return !entry.is_auto || (who.role !== undefined && MANAGE_ROLES.has(who.role))
}

function modelFixes(entry: AgentCannotRun, who: FixPermission): CannotRunFix[] {
  const move: CannotRunFix[] = entry.fix && mayMoveAgent(entry, who)
    ? [{
      kind: 'move',
      label: moveToFix(entry.fix.display_name),
      ariaLabel: moveAgentToFix(entry.name, entry.fix.display_name, entry.fix.provider_label),
      agentId: entry.agent_id,
    }]
    : []
  const link: CannotRunFix[] = KEY_REASONS.has(entry.reason.code)
    ? [{
      kind: 'link',
      label: goToProviderFor(entry.provider_label),
      ariaLabel: goToProviderFor(entry.provider_label),
      href: `${SETTINGS_MODELS_PATH}#${providerBlockAnchor(canonicalProvider(entry.provider))}`,
    }]
    : []
  return [...move, ...link]
}

/** This agent's reasons: today's first, then PRD-287's. None when it can run. */
export function cannotRunReasons(
  agent: { readonly id: number; readonly unavailable: string | null },
  read: CannotRunRead | null | undefined,
  who: FixPermission,
): CannotRunReason[] {
  const today: CannotRunReason[] = agent.unavailable
    ? [{ source: 'availability', code: AVAILABILITY_CODE, message: agent.unavailable, fixes: [] }]
    : []
  const entry = read?.agents.find((row) => row.agent_id === agent.id)
  const model: CannotRunReason[] = entry
    ? [{ source: 'model', code: entry.reason.code, message: entry.reason.message, fixes: modelFixes(entry, who) }]
    : []
  return [...today, ...model]
}

/** The ids of every agent that cannot run, from both reads. */
export function cannotRunIds(
  agents: readonly { readonly id: number; readonly unavailable: string | null }[],
  read: CannotRunRead | null | undefined,
): ReadonlySet<number> {
  const fromList = agents.filter((agent) => agent.unavailable).map((agent) => agent.id)
  const fromModels = (read?.agents ?? []).map((row) => row.agent_id)
  return new Set([...fromList, ...fromModels])
}

export type AgentStatusTone = 'active' | 'paused' | 'error'

export interface AgentStatusView {
  readonly word: string
  readonly tone: AgentStatusTone
}

/** The stored status a module sets on its agents while it is off (PRD-290 D4); no person sets it. */
export const MODULE_PAUSED_STATUS = 'paused'

/**
 * D9: Error for an agent that cannot run; Active for `active`; "Paused: its module is off" for `paused`
 * (PRD-290 D4); Paused for anything else stored.
 */
export function agentStatusOf(status: string, cannotRun: boolean): AgentStatusView {
  if (cannotRun) return { word: STATUS_ERROR, tone: 'error' }
  if (status === 'active') return { word: STATUS_ACTIVE, tone: 'active' }
  if (status === MODULE_PAUSED_STATUS) return { word: STATUS_MODULE_PAUSED, tone: 'paused' }
  return { word: STATUS_PAUSED, tone: 'paused' }
}

/** The dot's colour and the word's colour for each tone, on tokens. */
export const STATUS_DOT_CLASS: Readonly<Record<AgentStatusTone, string>> = {
  active: 'bg-success',
  paused: 'bg-warning',
  error: 'bg-destructive',
}

export const STATUS_TEXT_CLASS: Readonly<Record<AgentStatusTone, string>> = {
  active: 'text-muted-foreground',
  paused: 'text-muted-foreground',
  error: 'text-destructive',
}

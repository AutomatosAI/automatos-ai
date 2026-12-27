/**
 * PRD-287 §4.6 and §4.7 — the words of a key's result (US-402, US-403) and of Settings → Models' "Agents
 * that cannot run" (US-405). Where a route answers a sentence (a reason, a refusal, the fallback's
 * `message`), the screens show the route's own; this file holds the labels around them.
 */
import { routeText } from '@/components/models/model-copy'

/** Auto, by its name (AGENTS.md: Auto is a name). */
export const AUTO_NAME = 'Auto'

// After a key is saved or tested
export const KEY_RESULT_LABEL = 'What the key changed'
export const AGENTS_STILL_STOPPED = 'These agents still cannot run on their models:'
export const MOVE_THEM_TOO = 'Move them too'
export const MOVE_THEM_TOO_HINT = 'Moves each of them to the workspace’s default model. Nothing moves until you press it.'
export const MOVING = 'Moving…'
export const SWITCHING = 'Switching…'
export const DISMISS = 'Dismiss'
export const DONE = 'Done'
export const KEY_WORKS = 'The key works'

export function switchAutoTo(modelId: string, providerLabel: string): string {
  return `Switch Auto to ${modelId} (${providerLabel})?`
}

export function autoNowRunsOn(modelId: string, providerLabel: string): string {
  return `Auto now runs on ${modelId} (${providerLabel}).`
}

export function moreAgents(count: number): string {
  return `And ${count} more ${count === 1 ? 'agent' : 'agents'} not listed here. See Settings → Models.`
}

// After a move
export const MOVED_TITLE = 'Moved'
export const NOT_MOVED_TITLE = 'Not moved'

export function movedTo(name: string, modelId: string, providerLabel: string): string {
  return `${name}: now on ${routeText(modelId, providerLabel)}`
}

export function notMovedBecause(name: string | null, agentId: number, reason: string): string {
  return `${name ?? `Agent ${agentId}`}: ${reason}`
}

// Settings → Models, section 2
export const CANNOT_RUN_TITLE = 'Agents that cannot run'
export const CANNOT_RUN_DESCRIPTION = 'Each of these agents stops when it is asked to work, until its model can run again.'
export const CANNOT_RUN_FAILED = 'Which agents cannot run could not be checked just now.'
export const RUNNING_BY_FALLBACK_TITLE = 'Running through another provider'
export const GO_TO_PROVIDER = 'Go to the provider'
export const AGENTS_ONLY_EDITORS = 'Only someone who may change agents can move them.'

export function cannotRunCount(total: number): string {
  return `${total} ${total === 1 ? 'agent cannot' : 'agents cannot'} run`
}

export function moveToFix(displayName: string): string {
  return `Move to ${displayName}`
}

export function moveAgentToFix(name: string, displayName: string, providerLabel: string): string {
  return `Move ${name} to ${displayName} on ${providerLabel}`
}

export function goToProviderFor(label: string): string {
  return `Go to ${label} under Providers`
}

export function moreCannotRun(count: number): string {
  return `And ${count} more not listed here.`
}

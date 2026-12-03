/**
 * PRD-290 §4.2 — the words of the head's controls: the status control, its one question, Chat and Pin.
 */
import { MAX_PINNED } from '@/hooks/use-pinned-agents'
import { STATUS_ACTIVE, STATUS_PAUSED } from '../agent-page-copy'
import type { StatusChoice } from './status-model'

export const STATUS_WORDS: Readonly<Record<StatusChoice, string>> = {
  active: STATUS_ACTIVE,
  paused: STATUS_PAUSED,
}

export const STATUS_LIST_LABEL = 'Status'

/** The control's name for a screen reader: "Status: Active. Change status". */
export function statusButtonLabel(word: string): string {
  return `Status: ${word}. Change status`
}

// The question asked before changing an agent that has tasks in progress
export const CANCEL = 'Cancel'
export const CHECKING_TASKS = 'Checking tasks in progress…'

export function confirmTitle(choice: StatusChoice, agentName: string): string {
  return choice === 'paused' ? `Pause ${agentName}?` : `Make ${agentName} active?`
}

export function confirmAction(choice: StatusChoice): string {
  return choice === 'paused' ? 'Pause agent' : 'Make active'
}

/** "Invoice Desk has 2 tasks in progress." */
export function inProgressSentence(agentName: string, count: number): string {
  return `${agentName} has ${count} ${count === 1 ? 'task' : 'tasks'} in progress.`
}

/** Said when the board did not answer, so the count is not known. */
export function inProgressUnknownSentence(agentName: string): string {
  return `The board did not say whether ${agentName} has tasks in progress.`
}

// A failed change
export const STATUS_NOT_CHANGED = 'The status was not changed.'

export function statusNotChanged(reason: string | null): string {
  return reason ? `${STATUS_NOT_CHANGED.replace(/\.$/, '')}: ${reason.replace(/\.+$/, '')}.` : `${STATUS_NOT_CHANGED} Try again.`
}

// Chat and Pin
export const CHAT = 'Chat'
export const PIN_TO_CHAT = 'Pin to Chat'
export const UNPIN_FROM_CHAT = 'Unpin from Chat'
export const PIN_FULL = `Max ${MAX_PINNED} agents`
export const PIN_FULL_SENTENCE = `Max ${MAX_PINNED} agents are pinned to Chat. Unpin one to pin this agent.`

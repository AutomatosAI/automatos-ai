/**
 * PRD-290 §4.5 — what one Save press does with the page's unsaved parts, as pure functions.
 *
 * A part is one thing a tab saves through its own existing call (the settings that General, Model and Tools
 * share; Persona; Heartbeat). Save runs every dirty part, one after another, and does not stop at the first
 * failure: a part that fails stays dirty (it keeps its own form), and the sentence names it by its label.
 */
import { AGENT_PAGE_TABS } from '@/lib/agents/agent-address'
import type { AgentPageTab } from '@/lib/agents/agent-address'
import type { ApiHttpError } from '@/lib/api-client'
import { notSavedMessage } from '../agent-page-copy'
import type { PartFailure } from '../agent-page-copy'

export interface DraftPart {
  /** Unique on the page ('settings', 'persona', 'heartbeat'). */
  readonly id: string
  /**
   * The tab this part's unsaved changes are on. A part that spans tabs gives a list: only the tabs that are
   * dirty now, so the tab row marks each of them and no other.
   */
  readonly tab: AgentPageTab | readonly AgentPageTab[]
  /** The part's name in "<label> was not saved." ('Persona', 'General and Model'). */
  readonly label: string
  readonly dirty: boolean
  /** Saves through the part's own call; rejects when the save failed (the part then stays dirty). */
  save(): Promise<void>
  /** Puts the part back to what was last loaded or saved. */
  discard(): void
}

export interface SaveOutcome {
  /** The labels of the parts that failed, in the order they ran; empty when everything saved. */
  readonly failed: readonly string[]
  /** The sentence to show; null when everything saved. */
  readonly message: string | null
}

const CLIENT_ERROR_MIN = 400
const SERVER_ERROR_MIN = 500

export function tabsOf(part: Pick<DraftPart, 'tab'>): readonly AgentPageTab[] {
  return typeof part.tab === 'string' ? [part.tab] : part.tab
}

/** The tabs with unsaved changes, in the tab row's order. */
export function dirtyTabsOf(parts: readonly Pick<DraftPart, 'tab' | 'dirty'>[]): AgentPageTab[] {
  const dirty = new Set(parts.filter((part) => part.dirty).flatMap((part) => [...tabsOf(part)]))
  return AGENT_PAGE_TABS.filter((tab) => dirty.has(tab))
}

/**
 * A part's own refusal, before any call: its message is written for the person and shown as it is
 * (`throw new DraftRefusal('Agent name is required')`).
 */
export class DraftRefusal extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'DraftRefusal'
  }
}

/**
 * The sentence that says why a part was not saved: a `DraftRefusal`'s, or the server's when it refused the
 * change (a 4xx carries the route's own `detail`, written for the person); null for a failure whose
 * message could leak internals (a 5xx, no answer, a thrown bug).
 */
export function refusalOf(error: unknown): string | null {
  if (error instanceof DraftRefusal) return error.message
  const status = (error as ApiHttpError | null)?.status
  if (typeof status !== 'number' || status < CLIENT_ERROR_MIN || status >= SERVER_ERROR_MIN) return null
  const message = (error as Error).message
  return typeof message === 'string' && message.trim() ? message.trim() : null
}

/** Runs every dirty part's save in turn, past any failure, and says which failed. */
export async function saveParts(parts: readonly DraftPart[]): Promise<SaveOutcome> {
  const dirty = parts.filter((part) => part.dirty)
  const failures: PartFailure[] = []
  for (const part of dirty) {
    try {
      await part.save()
    } catch (error) {
      console.error(`[agent page] saving "${part.label}" failed`, error)
      failures.push({ label: part.label, reason: refusalOf(error) })
    }
  }
  if (failures.length === 0) return { failed: [], message: null }
  return { failed: failures.map((failure) => failure.label), message: notSavedMessage(failures, dirty.length - failures.length) }
}

/** Puts every dirty part back. */
export function discardParts(parts: readonly DraftPart[]): void {
  parts.filter((part) => part.dirty).forEach((part) => part.discard())
}

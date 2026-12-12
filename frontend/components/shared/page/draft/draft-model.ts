/**
 * PRD-291 §4.5, shared by PRD-293 US-401 — what one Save press does with a page's unsaved parts, as pure
 * functions.
 *
 * A part is one thing a page saves through its own existing call (on the agent page: the settings that General,
 * Model and Tools share; Persona; Heartbeat). Its changes sit in one or more areas of the page (a tab, a card),
 * named by the page's own ids and labels. Save runs every dirty part, one after another, and does not stop at
 * the first failure: a part that fails stays dirty (it keeps its own form), and the sentence names it by its
 * label.
 */
import type { ApiHttpError } from '@/lib/api-client'
import { notSavedMessage } from '../page-copy'
import type { PartFailure } from '../page-copy'

/** One area of a page a part's changes can sit in: its id and the label the Save bar and the question name. */
export interface DraftArea {
  readonly id: string
  readonly label: string
}

export interface DraftPart {
  /** Unique on the page ('settings', 'persona', 'heartbeat'). */
  readonly id: string
  /**
   * The area this part's unsaved changes are in, by the area's id. A part that spans areas gives a list: only
   * the areas that are dirty now, so the page marks each of them and no other.
   */
  readonly area: string | readonly string[]
  /** The part's name in "<label> was not saved." ('Persona', 'General and Model'). */
  readonly label: string
  readonly dirty: boolean
  /**
   * Why the part cannot be saved as it stands (PRD-301: a look that does not read), or null. While a dirty part
   * says so, Save is off with the reason, and a Save pressed elsewhere (the leave question) fails it with the reason.
   */
  readonly blocked?: string | null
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

export function areasOf(part: Pick<DraftPart, 'area'>): readonly string[] {
  return typeof part.area === 'string' ? [part.area] : part.area
}

/** The areas with unsaved changes, in the page's order; an id the page did not list is left out. */
export function dirtyAreasOf(parts: readonly Pick<DraftPart, 'area' | 'dirty'>[], areas: readonly DraftArea[]): DraftArea[] {
  const dirty = new Set(parts.filter((part) => part.dirty).flatMap((part) => [...areasOf(part)]))
  return areas.filter((area) => dirty.has(area.id))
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
    if (part.blocked) {
      failures.push({ label: part.label, reason: part.blocked })
      continue
    }
    try {
      await part.save()
    } catch (error) {
      console.error(`[page draft] saving "${part.label}" failed`, error)
      failures.push({ label: part.label, reason: refusalOf(error) })
    }
  }
  if (failures.length === 0) return { failed: [], message: null }
  return { failed: failures.map((failure) => failure.label), message: notSavedMessage(failures, dirty.length - failures.length) }
}

/** Why Save is off: the first dirty part's reason it cannot be saved, or null. */
export function blockedReasonOf(parts: readonly Pick<DraftPart, 'dirty' | 'blocked'>[]): string | null {
  return parts.find((part) => part.dirty && part.blocked)?.blocked ?? null
}

/** Puts every dirty part back. */
export function discardParts(parts: readonly DraftPart[]): void {
  parts.filter((part) => part.dirty).forEach((part) => part.discard())
}

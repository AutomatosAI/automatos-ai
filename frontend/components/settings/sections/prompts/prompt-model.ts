/**
 * PRD-294 §4.4, §4.5, §4.8 — the pure rules of Settings → Prompts: its addresses, which version is the draft and
 * which is live, whether a run is still under way, and the names a refusal sentence names.
 */
import { setWhenLine } from '@/components/settings/parts/parts-copy'
import { refusalOf } from '@/components/shared/page/draft/draft-model'
import type { ApiHttpError } from '@/lib/api-client'
import type {
  PromptChange, PromptTestRunState, PromptTestRunSummary, PromptVersion, StoredPrompt,
} from '@/lib/api/system-prompts'
import { settingsSectionHref } from '@/lib/settings/sections'

import { whoDid } from './copy'

/** The query parameter a prompt is opened in place under, by its slug (a ticket's link uses the same). */
export const PROMPT_PARAM = 'prompt'
/** The query parameter a test run's result is shown under, beside `prompt`. */
export const RUN_PARAM = 'run'

/**
 * A change note's length, as the server takes it: the same number as `CHANGE_NOTE_MAX_CHARS` in
 * `orchestrator/core/models/system_prompts.py` (the typed client does not export it). Change both together.
 */
export const NOTE_MAX_CHARS = 500

/** How often a run that is queued or running is read again. */
export const RUN_POLL_MS = 2_500
/** How many failed reads in a row a run under way is tried again before following stops and says so. */
export const RUN_POLL_RETRIES = 3

export const NOT_FOUND_STATUS = 404
export const CONFLICT_STATUS = 409
export const UNPROCESSABLE_STATUS = 422

/** A cost in US dollars, to the cent below a dollar's tenth. */
const COST_DIGITS = 4
const USD = '$'

const ACTIVE_STATES: ReadonlySet<PromptTestRunState> = new Set<PromptTestRunState>(['queued', 'running'])

export function isRunActive(state: PromptTestRunState): boolean {
  return ACTIVE_STATES.has(state)
}

/**
 * A run of the live text against itself: a re-test on the model it runs on now (after a model change, or HARNESS's
 * own test). It is shown as a test of the live version, never as a draft beside it.
 */
export function isLiveRetest(run: Pick<PromptTestRunSummary, 'draft_version_id' | 'live_version_id'>): boolean {
  return run.live_version_id !== null && run.draft_version_id === run.live_version_id
}

/** Who started a run, in words: a name, "the system", or null (a person who is gone). */
export function startedBy(run: Pick<PromptTestRunSummary, 'started_by' | 'started_by_name'>): string | null {
  return whoDid(run.started_by_name, run.started_by)
}

/** The address of the list, of a prompt opened in place, or of one of its test runs. */
export function promptsHref(slug?: string, runId?: string | null): string {
  if (!slug) return settingsSectionHref('prompts')
  const params: Record<string, string> = { [PROMPT_PARAM]: slug, ...(runId ? { [RUN_PARAM]: runId } : {}) }
  return settingsSectionHref('prompts', { params })
}

/**
 * What an opened prompt's screens need of it: a stored prompt, or one of a workspace's own (PRD-307), whose `id` is
 * the address its calls go to.
 */
export interface OpenedPrompt extends Pick<
  StoredPrompt, 'id' | 'slug' | 'display_name' | 'active_version_number' | 'active_content' | 'needs_passing_test'
> {
  /** The names the code fills in; null: none are said (a workspace's own prompt). */
  readonly placeholders: readonly string[] | null
  /** The values every test case gives, no more and no fewer; undefined: a case takes the names of the others. */
  readonly case_keys?: readonly string[]
}

/** The newest draft: the versions come newest first. */
export function newestDraft(versions: readonly PromptVersion[]): PromptVersion | undefined {
  return versions.find((version) => version.status === 'draft')
}

export function liveVersion(versions: readonly PromptVersion[]): PromptVersion | undefined {
  return versions.find((version) => version.status === 'active')
}

/** The newest change that made this version live (the record comes newest first). */
export function changeFor(changes: readonly PromptChange[], versionNumber: number): PromptChange | undefined {
  return changes.find((change) => change.to_version === versionNumber)
}

const TOKEN = /\{([A-Za-z_][A-Za-z0-9_]*)\}/g

/** The `{name}` tokens a refusal sentence names, in order, once each. */
export function namesIn(sentence: string | null): string[] {
  if (!sentence) return []
  return Array.from(new Set(Array.from(sentence.matchAll(TOKEN), (match) => match[1])))
}

export function statusOf(error: unknown): number | undefined {
  return (error as ApiHttpError | null)?.status
}

const STRUCTURED = /^[[{]/

/** The server's own sentence for a refused change (a 4xx), never a structure or a transport message. */
export function refusalSentence(error: unknown): string | null {
  const sentence = refusalOf(error)
  return sentence && !STRUCTURED.test(sentence) ? sentence : null
}

/** "12 October 2026", or null. */
export function dayOf(at: string | null | undefined): string | null {
  return at ? setWhenLine(at, null) : null
}

export function costWords(usd: number): string {
  return `${USD}${usd.toFixed(COST_DIGITS)}`
}

/** Text lines to a list, blank lines dropped. */
export function linesOf(text: string): string[] {
  return text.split('\n').map((line) => line.trim()).filter(Boolean)
}

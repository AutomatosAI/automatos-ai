/**
 * The PDLC front page's half of `/api/v1/pdlc/*`: what the server says about changes and apps in plain words. The
 * server writes every sentence here (its `plain_words.py`); a screen prints them and never works out a verdict.
 */
import { apiClient } from '@/lib/api-client'
import type { PdlcChangeProof } from './pdlc'

export type PdlcVerdict = 'safe' | 'not_yet' | 'checking' | 'could_not_check' | 'finished' | 'stopped'
export type PdlcAppState = 'working' | 'failing' | 'checking' | 'not_checked'
export type PdlcCheckedState = 'ok' | 'bad' | 'note' | 'unknown'

/** Who may change what is missing in an app's settings. An admin may do all that an editor may. */
export type PdlcSettingsRole = 'admin' | 'editor'

/** What in an app's settings is missing: how its tests are run, how it is set up, where its tests write their results, and
 * whether changes from someone else's copy are checked. */
export type PdlcSettingsField = 'tests' | 'setup' | 'results' | 'forks'

export interface PdlcChangeWords {
  readonly run_id: string
  readonly href: string
  readonly app: { readonly id: string; readonly name: string } | null
  /** The change's own title. */
  readonly what: string
  readonly made_by: string | null
  readonly at: string | null
  readonly verdict: PdlcVerdict
  readonly headline: string
  readonly why: string
  /** What the button that opens it says. */
  readonly action: string
  /** The ticket it was built from, or that its release is signed on. An older server doesn't send it. */
  readonly ticket?: { readonly href: string; readonly label: string } | null
}

export interface PdlcAppWords {
  readonly id: string
  readonly name: string
  readonly href: string
  readonly state: PdlcAppState
  readonly text: string
  /** When `at_text` ("Last released", "Last checked") was: the day is the reader's, so `text` doesn't name it. */
  readonly at?: string | null
  readonly at_text?: string | null
  /** The tests that failed, by names people can read. This and the next two: an older server doesn't send them. */
  readonly failing?: readonly string[]
  /** What to do now, when the last check failed or couldn't be done. */
  readonly fix?: string | null
  /** What has to change in the app's settings, and who may change it, when it is put right there. */
  readonly fix_in_settings?: {
    readonly field: PdlcSettingsField
    readonly who: PdlcSettingsRole
    /** The settings were changed after the last check, so a new one may say more. */
    readonly changed_since: boolean
  } | null
  readonly check_again?: { readonly may: boolean; readonly why_not: string | null }
}

/** `text` leaves the day out: it is in `at`. */
export interface PdlcFinishedWords {
  readonly text: string
  readonly at: string | null
  readonly href: string
}

export interface PdlcHome {
  readonly waiting: readonly PdlcChangeWords[]
  readonly waiting_total: number
  readonly checking: readonly PdlcChangeWords[]
  readonly apps: readonly PdlcAppWords[]
  readonly finished: readonly PdlcFinishedWords[]
}

export interface PdlcCheckedWords {
  readonly key: string
  readonly state: PdlcCheckedState
  readonly text: string
  readonly items: readonly string[]
}

export interface PdlcApproveWords {
  readonly may: boolean
  readonly card_id: number | null
  readonly why_not: string | null
  readonly still_needed: number
  /** What happens if they approve. */
  readonly does: string
  /** The word this card takes for yes. Null: it can't be answered here. */
  readonly answer: 'yes' | 'done' | null
  readonly confirm_not_author: boolean
}

export interface PdlcSendBackWords {
  readonly may: boolean
  readonly to: string | null
  readonly why_not: string | null
  readonly preview: string
  readonly sent_at: string | null
  readonly sent_by?: string | null
}

/** `in_words` on one change: the sentence, what was checked, what happens next and what this person may do. */
export interface PdlcChangeInWords extends PdlcChangeWords {
  readonly checked: readonly PdlcCheckedWords[]
  readonly next: readonly string[]
  readonly approve: PdlcApproveWords
  readonly send_back: PdlcSendBackWords
  readonly check_again: { readonly may: boolean; readonly why_not: string | null }
  /** Only GitHub didn't answer: looking again is enough, and nothing has to be tested again. */
  readonly look_again?: boolean
  /** Where what kept us from knowing is put right. This and the next: an older server doesn't send them. */
  readonly settings?: {
    readonly href: string
    readonly label: string
    readonly who: PdlcSettingsRole
    /** The app was changed after this check, so a new one may say more. */
    readonly changed_since: boolean
  } | null
  /** The change where its code is, for whoever merges it there. */
  readonly on_github?: { readonly href: string; readonly label: string } | null
  /** The check that took the place of this one. */
  readonly newest?: { readonly href: string; readonly label: string } | null
}

export interface PdlcOpenChange {
  readonly pull: number
  readonly title: string
  readonly made_by: string
  readonly updated_at: string
  readonly last_check: PdlcChangeWords | null
}

export interface GithubRepo {
  readonly name: string
  readonly full_name: string
  readonly default_branch: string
  readonly updated_at?: string | null
}

export interface GithubRepoPage {
  readonly repos: readonly GithubRepo[]
  readonly page: number
  readonly per_page: number
  /** The GitHub name the workspace signed in with, when the server knows it. */
  readonly account?: string | null
}

/** The most GitHub gives in one page. */
export const REPOS_PER_PAGE = 100

export function getPdlcHome(): Promise<PdlcHome> {
  return apiClient.get<PdlcHome>('/api/v1/pdlc/home')
}

export function listPdlcOpenChanges(appId: string): Promise<{ items: PdlcOpenChange[] }> {
  return apiClient.get<{ items: PdlcOpenChange[] }>(`/api/v1/pdlc/apps/${encodeURIComponent(appId)}/open-changes`)
}

/** `note_added` is false when someone else had sent it back already: the comment there is theirs, without this note. */
export type PdlcSentBack = PdlcChangeProof & { readonly note_added?: boolean }

export function sendBackPdlcChange(runId: string, note: string | null): Promise<PdlcSentBack> {
  return apiClient.post<PdlcSentBack>(`/api/v1/pdlc/changes/${encodeURIComponent(runId)}/send-back`, { note })
}

export function listGithubRepos(workspaceId: string, page: number): Promise<GithubRepoPage> {
  return apiClient.listGithubRepos(workspaceId, page, REPOS_PER_PAGE) as Promise<GithubRepoPage>
}

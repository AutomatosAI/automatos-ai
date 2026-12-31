/**
 * The signed build the server offers for an approval or a promotion (`services/pdlc/build_to_approve.py`), so that nobody types its
 * codes. `image_digest` and `commit_sha` go back exactly as they came: the server checks them again before it does anything.
 */
export interface BuildCodes {
  readonly image_digest: string
  readonly commit_sha: string
}

export interface FoundBuild extends BuildCodes {
  readonly available: true
  readonly source_run_id: string | null
  readonly release_id: string | null
  readonly built_at: string | null
  readonly change_title: string | null
  /** Why this is not the newest build, as whole sentences. */
  readonly newer_build_note: string | null
  /** Only where a build is tried before it is released: that it is not released yet, and why. */
  readonly not_released_note?: string | null
}

export interface NoBuild {
  readonly available: false
  readonly reason_code?: string | null
  /** Plain words, with the next step in them. */
  readonly reason: string | null
}

export type BuildToApprove = FoundBuild | NoBuild

/** What a yes does to the app itself. The server says it in words next to this. */
export type AppRollout = 'deploys_now' | 'pull_request' | 'needs_repository' | 'not_by_automatos'

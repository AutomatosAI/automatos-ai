/**
 * PRD-293 §4.5 — the state of a section's first read, as the section frame takes it: still out, failed (with
 * Retry, and a sentence on what keeps working meanwhile), or answered.
 *
 * `sectionReadOf` builds it from one or more reads (a react-query result has every field it needs). A read that
 * answered once and then failed to refresh keeps its answer on the screen: only a read that never answered is a
 * failed load. A read being tried again shows as loading, so Retry is seen to do something.
 */

export type SectionRead =
  | { readonly state: 'loading' }
  | {
      readonly state: 'failed'
      /** Reads again every read that failed. */
      readonly retry: () => void
      /** One sentence after "Nothing was changed.": what keeps working meanwhile. */
      readonly detail?: string
    }
  | { readonly state: 'ready' }

export const SECTION_READY: SectionRead = { state: 'ready' }
export const SECTION_LOADING: SectionRead = { state: 'loading' }

/** What `sectionReadOf` needs of a read; a react-query result is one. */
export interface ReadLike {
  /** Undefined until the read has answered once. */
  readonly data: unknown
  readonly isError: boolean
  /** True while the read is out, the first time or again after Retry. */
  readonly isFetching: boolean
  refetch(): unknown
}

function neverAnswered(read: ReadLike): boolean {
  return read.data === undefined
}

/** The state of the section's reads together: failed, loading, or ready once every read has answered. */
export function sectionReadOf(reads: readonly ReadLike[], detail?: string): SectionRead {
  const failed = reads.filter((read) => neverAnswered(read) && read.isError && !read.isFetching)
  if (failed.length > 0) {
    return { state: 'failed', detail, retry: () => failed.forEach((read) => { void read.refetch() }) }
  }
  return reads.some(neverAnswered) ? SECTION_LOADING : SECTION_READY
}

/**
 * PRD-292 §4.7 (US-205, D7) — what a Summary widget shows when its read failed: a dash in the muted tone where its
 * number was, and one plain line where its rows were. Never a 0, an empty state that claims all is well ("No tasks
 * yet", "All quiet") or a healthy colour. While a read loads, the widget keeps its own loading look.
 */

/** The muted dash a failed number shows. */
export const NOT_LOADED_DASH = '—'

/** The name a screen reader hears for the dash. */
const NOT_LOADED_LABEL = 'Not loaded'

/** What a react-query read says, as far as a widget needs it. */
interface Read {
  readonly data?: unknown
  readonly isError?: boolean
}

/** A read failed when it errored and has nothing to show (a failed refetch keeps the last answer on screen). */
export function readFailed(read: Read): boolean {
  return read.isError === true && read.data === undefined
}

/** The muted dash, in a widget's header where its number was. */
export function NotLoadedDash() {
  return (
    <span className="text-xs text-muted-foreground" aria-label={NOT_LOADED_LABEL} title={NOT_LOADED_LABEL}>
      {NOT_LOADED_DASH}
    </span>
  )
}

/** The line in a widget's body where its rows were: "<what> could not be loaded. Try again shortly." */
export function WidgetNotLoaded({ what }: { what: string }) {
  return (
    <p role="status" className="px-4 py-3 text-xs text-muted-foreground">
      {what} could not be loaded. Try again shortly.
    </p>
  )
}

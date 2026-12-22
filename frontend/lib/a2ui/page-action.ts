/**
 * PRD-300 §5.2 (US-221): an action a component of a page raised, as the page's host is handed it by `PageSurface`
 * (components/a2ui/page-surface.tsx): the event's name, its context as the message gave it, and the id of the
 * component that raised it. Pure, with no import of the A2UI libraries, so the host's own reading of it
 * (lib/described-pages/record-parts.ts) runs anywhere.
 */

export interface PageAction {
  readonly name: string
  readonly context: Readonly<Record<string, unknown>>
  readonly sourceComponentId: string
}

/** Told each action a component of the page raises. */
export type PageActionListener = (action: PageAction) => void

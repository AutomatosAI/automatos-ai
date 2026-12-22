/**
 * PRD-293 §4.5 — what a section keeps of the person's edits when a save lands. The inputs stay usable while a
 * save is out, so the person may go on typing: a save clears only what it sent, as it was sent. An edit made since
 * (a row typed again, a row first touched during the save) stays, and so stays unsaved.
 */

/** `now` without each entry that `sent` holds with the same value. */
export function editsSinceSave<T extends object>(now: T, sent: Partial<T>): T {
  const sentValues = sent as Readonly<Record<string, unknown>>
  const kept = Object.entries(now).filter(([key, value]) => !Object.prototype.hasOwnProperty.call(sentValues, key) || sentValues[key] !== value)
  return Object.fromEntries(kept) as T
}

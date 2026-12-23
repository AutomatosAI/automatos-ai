/**
 * PRD-315 — what the person typed on the monthly media cap (`socials.media_monthly_cap_usd`), apart from what was
 * read, as pure functions. Nothing is sent while the box does not hold an amount the server takes
 * (`api/socials_media_tools.py`): dollars, 0 or more, up to `MAX_CAP_USD`. Zero is an amount: it stops paid media.
 */
import type { SocialMediaToolsResponse } from '@/lib/brand-style-types'

/** The server's highest cap (`MAX_CAP_USD`). */
export const MAX_CAP_USD = 100_000

const AMOUNT = /^\d+(\.\d{1,2})?$/

/** The amount typed; undefined when it is not one the cap can be. */
export function capOf(text: string): number | undefined {
  const typed = text.trim()
  const amount = AMOUNT.test(typed) ? Number(typed) : Number.NaN
  return amount <= MAX_CAP_USD ? amount : undefined
}

export interface MediaCapForm {
  readonly text: string
  /** The cap to save; undefined while the box does not read as one. */
  readonly amount: number | undefined
  readonly dirty: boolean
}

/** The box before the cap is read: nothing to show, and nothing to save. */
export const NOTHING_READ: MediaCapForm = { text: '', amount: undefined, dirty: false }

/**
 * The box as it stands: the saved cap, or what was typed over it. An amount equal to the saved one is no change.
 * A saved value the server could not read is answered as 0 with a `problem`: the box is then empty, so that any
 * amount typed, 0 included, is a change.
 */
export function mediaCapForm(caps: SocialMediaToolsResponse['caps'], typed: string | null): MediaCapForm {
  const saved = caps.problem === null ? caps.monthly_usd : undefined
  const savedText = saved === undefined ? '' : String(saved)
  if (typed === null || typed === savedText) return { text: savedText, amount: saved, dirty: false }
  const amount = capOf(typed)
  return { text: typed, amount, dirty: amount === undefined || amount !== saved }
}

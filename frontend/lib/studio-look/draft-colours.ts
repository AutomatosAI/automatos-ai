/**
 * PRD-301 §4.1, §4.5 — the colour work of the look editor's draft: reading a typed hex, setting one colour (from
 * Studio's own colours when the look had none, the tokens derived again for both tones), making one tone from the
 * other, and reading the check's results field by field with the fix each offers.
 *
 * Pure, no React. The derivation and the check are lib/studio-look/tokens.ts and check.ts, so the editor runs
 * exactly what the page paints and the server checks again (D7).
 */
import { mixHex } from '@/lib/look-kit/contrast'

import { readableFix } from './check'
import type { StudioColourField, StudioColours, StudioLookError, StudioTone, StudioToneColours } from './contract'
import { STUDIO_COLOUR_FIELDS, STUDIO_TONES } from './contract'
import { STUDIO_OWN_COLOURS, deriveStudioTokens } from './tokens'

const HEX_DIGITS = /^#?([0-9a-f]{3}|[0-9a-f]{6})$/i
const SHORT_HEX_LENGTH = 3
const WHITE = '#ffffff'
const BLACK = '#000000'

/** `#rrggbb` in lower case from what a person typed (`#abc`, `abc`, `#AABBCC`), or null when it is not a colour. */
export function normaliseHex(typed: string): string | null {
  const match = HEX_DIGITS.exec(typed.trim())
  if (match === null) return null
  const digits = match[1].length === SHORT_HEX_LENGTH ? [...match[1]].map((digit) => digit + digit).join('') : match[1]
  return `#${digits.toLowerCase()}`
}

/** The ten colours with the tokens derived from them for both tones. */
export function coloursWithTokens(light: StudioToneColours, dark: StudioToneColours): StudioColours {
  return { light, dark, tokens: deriveStudioTokens(light, dark) }
}

/** The colours the editor shows: the look's, or Studio's own while the look has none (null). */
export function shownColours(colours: StudioColours | null): Readonly<Record<StudioTone, StudioToneColours>> {
  return colours ?? STUDIO_OWN_COLOURS
}

/** One colour set: from Studio's own when the look had none, then both tones' tokens derived again. */
export function withColour(colours: StudioColours | null, tone: StudioTone, field: StudioColourField, value: string): StudioColours {
  const from = shownColours(colours)
  const changed = { ...from[tone], [field]: value.toLowerCase() }
  return tone === 'light' ? coloursWithTokens(changed, from.dark) : coloursWithTokens(from.light, changed)
}

/**
 * The rule *Make the other tone from this one* follows, "swap ground and ink": the other tone's background is
 * this tone's text and its text this tone's background; its surface and border are mixed from its background
 * toward its text (SURFACE_TOWARD_INK, BORDER_TOWARD_INK); its accent is this accent moved toward white for Dark
 * and toward black for Light (ACCENT_SHIFT). The result is checked like any pick.
 */
export const OTHER_TONE_RULE = 'swap-ground-and-ink'
export const SURFACE_TOWARD_INK = 0.06
export const BORDER_TOWARD_INK = 0.18
export const ACCENT_SHIFT = 0.15

export function otherToneOf(colours: StudioToneColours, target: StudioTone): StudioToneColours {
  const background = colours.text
  const text = colours.background
  return {
    background,
    text,
    surface: mixHex(background, text, SURFACE_TOWARD_INK),
    border: mixHex(background, text, BORDER_TOWARD_INK),
    accent: mixHex(colours.accent, target === 'dark' ? WHITE : BLACK, ACCENT_SHIFT),
  }
}

export function otherTone(tone: StudioTone): StudioTone {
  return tone === 'light' ? 'dark' : 'light'
}

/** `from`'s colours kept; the other tone made from them by OTHER_TONE_RULE; tokens derived again. */
export function withOtherToneFrom(colours: StudioColours | null, from: StudioTone): StudioColours {
  const shown = shownColours(colours)
  const made = otherToneOf(shown[from], otherTone(from))
  return from === 'light' ? coloursWithTokens(shown.light, made) : coloursWithTokens(made, shown.dark)
}

/** Where an error's path points, when it names one colour: `colours.light.text` (or `light.text`). */
export interface ColourPlace {
  readonly tone: StudioTone
  readonly field: StudioColourField
}

const COLOUR_PATH = new RegExp(`(?:^|\\.)(${STUDIO_TONES.join('|')})\\.(${STUDIO_COLOUR_FIELDS.join('|')})$`)

export function colourPlaceOf(path: string): ColourPlace | null {
  const match = COLOUR_PATH.exec(path)
  return match === null ? null : { tone: match[1] as StudioTone, field: match[2] as StudioColourField }
}

/** The errors whose path names this colour. */
export function errorsAt(errors: readonly StudioLookError[], tone: StudioTone, field: StudioColourField): readonly StudioLookError[] {
  return errors.filter((error) => {
    const place = colourPlaceOf(error.path)
    return place !== null && place.tone === tone && place.field === field
  })
}

const IS_HEX = /^#[0-9a-f]{6}$/i

/**
 * The Fix a contrast error offers: the colour its path names, moved to the nearest that reads against the other
 * side of its pair (`readableFix`). Null when the error names no colour or its pair is not two colours.
 */
export function fixOf(error: StudioLookError, colours: StudioColours | null): (ColourPlace & { readonly value: string }) | null {
  const place = colourPlaceOf(error.path)
  if (place === null || error.pair === undefined) return null
  const own = shownColours(colours)[place.tone][place.field].toLowerCase()
  const { foreground, background, needed } = error.pair
  const other = foreground.toLowerCase() === own ? background : foreground
  if (!IS_HEX.test(other)) return null
  return { ...place, value: readableFix(own, other, needed).toLowerCase() }
}

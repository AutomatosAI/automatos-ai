import { contrastRatio, mixHex, readableOnAll } from '@/lib/look-kit/contrast'
import { rgba } from '@/lib/look-kit/css'
import { lookToStudioTokens, textFills } from '@/lib/look-kit/studio-tokens'
import type { LookCatalogue, LookGround } from '@/lib/look-kit/types'

import { STUDIO_TONES, type StudioTokenMap, type StudioTone, type StudioToneColours } from './contract'

/**
 * PRD-301 §4.4 (US-201) — a Studio look's ten colours as Studio's tokens. Each tone becomes a one-entry
 * LookCatalogue (one ground from the background, surface, text and border; one accent with an ink chosen
 * for contrast; Studio's own destructive colour as the error colour) and goes through look-kit's
 * lookToStudioTokens, so a Studio look paints Studio exactly as a theme's look already does. No second
 * token writer: everything derived (muted text, hover borders, the ring, the tints, the aliases, the
 * status tokens) is studio-tokens.ts's.
 */

/**
 * Studio's own five colours per tone, as app/globals.css's `.studio` and `.studio.dark` set them
 * (`--background`, `--card`, `--foreground`, `--border`, `--primary`), converted from their HSL
 * triplets with look-kit's hslToHex. Editing a colour of the *Studio* preset starts from these.
 */
export const STUDIO_OWN_COLOURS: Readonly<Record<StudioTone, StudioToneColours>> = {
  light: {
    background: '#f5ede0', // 38 50% 92%
    surface: '#ffffff', // 0 0% 100%
    text: '#1a1714', // 30 12% 9%
    border: '#dbd1bd', // 40 30% 80%
    accent: '#1a1714', // 30 12% 9%
  },
  dark: {
    background: '#1a1714', // 30 12% 9%
    surface: '#221f1c', // 30 10% 12%
    text: '#f0e8db', // 38 40% 90%
    border: '#3e3832', // 30 10% 22%
    accent: '#f0e8db', // 38 40% 90%
  },
}

/** Studio's own `--destructive` per tone (globals.css: 15 76% 42% Light, 15 80% 56% Dark): the error colour. */
export const STUDIO_DESTRUCTIVE: Readonly<Record<StudioTone, string>> = {
  light: '#bc421a',
  dark: '#e96235',
}

/** The secondary text (`--muted-foreground`) starts this far from the text toward the background (Studio's own step is about a third). */
export const TEXT2_TOWARD_BACKGROUND = 0.33
/** A ground's chip (Studio's `--secondary` over the page, `--muted` over a card): the text colour at this alpha. */
export const CHIP_ALPHA = 0.06
/** A ground's panel: the text colour at this alpha. */
export const PANEL_ALPHA = 0.03
/** The line is the border colour itself, fully opaque, so `--border` is the border the look names. */
export const LINE_ALPHA = 1
/** The inks tried on the accent, beside the ground's own text and background. */
export const ACCENT_INK_CANDIDATES: readonly string[] = ['#ffffff', '#111111']

/** The one ground and the one accent of a Studio look's catalogue. */
const GROUND_KEY = 'look'
const ACCENT_KEY = 'look'
const CATALOGUE_PREFIX = 'studio-look'
const NO_GLOW = { min: 0, max: 0 }

function catalogueOf(ground: LookGround, accent: LookCatalogue['accents'][string], errorColour: string): LookCatalogue {
  return {
    prefix: CATALOGUE_PREFIX,
    errorColour,
    glow: NO_GLOW,
    grounds: { [GROUND_KEY]: ground },
    accents: { [ACCENT_KEY]: accent },
    typeStyles: {},
    shells: {},
    lights: {},
  }
}

/** The ground's text2: TEXT2_TOWARD_BACKGROUND toward the background, pulled back toward the text until it reads on every text fill. */
function secondaryText(base: LookGround): string {
  const start = mixHex(base.text, base.bg, TEXT2_TOWARD_BACKGROUND)
  const fills = textFills(catalogueOf(base, { hex: base.text, ink: base.bg }, base.text), GROUND_KEY)
  return readableOnAll(start, fills, base.text)
}

/** A Studio look's ground for one tone. */
export function studioGround(colours: StudioToneColours): LookGround {
  const base: LookGround = {
    bg: colours.background,
    surface: colours.surface,
    text: colours.text,
    text2: colours.text,
    line: rgba(colours.border, LINE_ALPHA),
    chip: rgba(colours.text, CHIP_ALPHA),
    panel: rgba(colours.text, PANEL_ALPHA),
  }
  return { ...base, text2: secondaryText(base) }
}

/** The ink that reads best on the accent: the ground's text or background, or white or near-black; the first wins a tie. */
export function accentInk(colours: StudioToneColours): string {
  const candidates = [colours.text, colours.background, ...ACCENT_INK_CANDIDATES]
  return candidates.reduce((best, candidate) =>
    contrastRatio(candidate, colours.accent) > contrastRatio(best, colours.accent) ? candidate : best,
  )
}

/** One tone's catalogue: the ground, the accent with its ink, and Studio's own destructive colour. */
export function studioCatalogue(colours: StudioToneColours, tone: StudioTone): LookCatalogue {
  return catalogueOf(studioGround(colours), { hex: colours.accent, ink: accentInk(colours) }, STUDIO_DESTRUCTIVE[tone])
}

/** The tokens of one tone (lookToStudioTokens on its one-entry catalogue). */
export function deriveToneTokens(colours: StudioToneColours, tone: StudioTone): StudioTokenMap {
  return lookToStudioTokens(studioCatalogue(colours, tone), { ground: GROUND_KEY, accent: ACCENT_KEY })
}

/** Both tones' Studio tokens, from a look's ten colours: what `colours.tokens` carries. */
export function deriveStudioTokens(light: StudioToneColours, dark: StudioToneColours): Record<StudioTone, StudioTokenMap> {
  const byTone: Readonly<Record<StudioTone, StudioToneColours>> = { light, dark }
  return Object.fromEntries(STUDIO_TONES.map((tone) => [tone, deriveToneTokens(byTone[tone], tone)])) as Record<
    StudioTone,
    StudioTokenMap
  >
}

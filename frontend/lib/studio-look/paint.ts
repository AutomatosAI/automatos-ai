import { STUDIO_TONES, type StudioFont, type StudioFonts, type StudioLook, type StudioShape, type StudioTone } from './contract'
import { sanitizeStudioLookAttributes, sanitizeStudioLookVars } from './safe'
import {
  DENSITY_SPACE,
  LOOK_BORDER_WIDTH,
  LOOK_FONT_BODY,
  LOOK_FONT_CODE,
  LOOK_FONT_HEADING,
  LOOK_HEADING_CASE_ATTRIBUTE,
  LOOK_HEADING_WEIGHT,
  LOOK_MOTION_ATTRIBUTE,
  LOOK_RADIUS,
  LOOK_SPACE,
  SHADOW_VALUES,
} from './values'

/**
 * PRD-301 §4.4 (US-202, US-204) — a Studio look as the custom properties and attributes it sets on <html>
 * (and on the editor's scoped preview). Pure. Every value goes through safe.ts, so the result is only
 * known names with values of their own shape, whatever the look carried.
 *
 * - Colours: the look's own tokens for the tone, none when `look.colours` is null (Studio's own colours:
 *   globals.css paints them, nothing is set).
 * - Fonts: `--look-font-body/-heading/-code` from the font list's `family`, `--look-heading-weight`; a font id
 *   the list lacks, or a font of the wrong role for its place, sets nothing (today's face stays).
 * - Shape: `--radius` in px, `--look-border-width`, the four `--look-shadow-*`.
 * - Density: `--look-space`.
 */

const TEXT_ROLE: StudioFont['role'] = 'text'
const MONO_ROLE: StudioFont['role'] = 'mono'

function familyOf(fonts: readonly StudioFont[], id: string, role: StudioFont['role']): string | null {
  const font = fonts.find((entry) => entry.id === id)
  return font !== undefined && font.role === role ? font.family : null
}

function fontVars(picked: StudioFonts, fonts: readonly StudioFont[]): Readonly<Record<string, string>> {
  const entries: [string, string | null][] = [
    [LOOK_FONT_BODY, familyOf(fonts, picked.body, TEXT_ROLE)],
    [LOOK_FONT_HEADING, familyOf(fonts, picked.heading, TEXT_ROLE)],
    [LOOK_FONT_CODE, familyOf(fonts, picked.code, MONO_ROLE)],
    [LOOK_HEADING_WEIGHT, String(picked.headingWeight)],
  ]
  return Object.fromEntries(entries.filter((entry): entry is [string, string] => entry[1] !== null))
}

function shapeVars(shape: StudioShape): Readonly<Record<string, string>> {
  return {
    [LOOK_RADIUS]: `${shape.radius}px`,
    [LOOK_BORDER_WIDTH]: `${shape.borderWidth}px`,
    ...SHADOW_VALUES[shape.shadow],
  }
}

function colourVars(look: StudioLook, tone: StudioTone): Readonly<Record<string, string>> {
  return look.colours === null ? {} : look.colours.tokens[tone] ?? {}
}

/** Every custom property `look` sets for `tone`, checked (safe.ts). */
export function studioLookVars(look: StudioLook, tone: StudioTone, fonts: readonly StudioFont[]): Readonly<Record<string, string>> {
  return sanitizeStudioLookVars({
    ...colourVars(look, tone),
    ...fontVars(look.fonts, fonts),
    ...shapeVars(look.shape),
    [LOOK_SPACE]: DENSITY_SPACE[look.density],
  })
}

/** The attributes `look` sets: `data-look-motion` and `data-look-heading-case`, checked. */
export function studioLookAttributes(look: StudioLook): Readonly<Record<string, string>> {
  return sanitizeStudioLookAttributes({
    [LOOK_MOTION_ATTRIBUTE]: look.motion,
    [LOOK_HEADING_CASE_ATTRIBUTE]: look.fonts.headingCase,
  })
}

/** The rule each tone's properties go in: Light under `html.studio`, Dark under `html.studio.dark`. */
export const STUDIO_TONE_SELECTORS: Readonly<Record<StudioTone, string>> = {
  light: 'html.studio',
  dark: 'html.studio.dark',
}

function declarations(vars: Readonly<Record<string, string>>): string {
  // Re-checked here: this text goes into a <style> element as it is.
  return Object.entries(sanitizeStudioLookVars(vars))
    .map(([name, value]) => `${name}:${value};`)
    .join('')
}

/**
 * The first paint's stylesheet for `look`: both tones' properties, each under its tone's selector, so the
 * tone next-themes puts on <html> before paint picks the right ones. Only checked names and values.
 */
export function studioLookStyleText(look: StudioLook, fonts: readonly StudioFont[]): string {
  return STUDIO_TONES.map((tone) => `${STUDIO_TONE_SELECTORS[tone]}{${declarations(studioLookVars(look, tone, fonts))}}`).join('')
}

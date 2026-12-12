import type { HeadingWeight, StudioFont } from './contract'

/**
 * PRD-301 §4.6 (US-203) — the fonts the web can paint a Studio look with, by the ids of the bundled list
 * (`orchestrator/services/themes/data/studio_fonts.json`; studio-fonts.test.ts holds the two equal).
 *
 * A family is what `--look-font-body`, `--look-font-heading` and `--look-font-code` are set to: the
 * variable next/font binds on <html> for the font's files (app/studio-fonts.ts `--look-font-file-<id>`, or
 * core's `--font-*` for Geist, Geist Mono and Newsreader, app/core-fonts.ts), then generic fallbacks. No
 * quoted names: next/font gives each face a hashed family name, so only its variable reaches the files,
 * and a family must pass the first paint's value gate (css-value.ts isBootValue) to be painted.
 *
 * `weights` are the heading weights both apps ship for the font (static faces in Go; the web's files here
 * or core's), so a heading never takes a weight the browser would have to fake.
 */

const SANS_FALLBACK = 'ui-sans-serif, system-ui, sans-serif'
const SERIF_FALLBACK = 'Georgia, ui-serif, serif'
const MONO_FALLBACK = 'ui-monospace, monospace'
const LICENCE = 'OFL-1.1'
/** The variable app/studio-fonts.ts binds for a bundled font's files. */
export const STUDIO_FONT_FILE_VARIABLE_PREFIX = '--look-font-file-'

export function studioFontFileVariable(id: string): string {
  return `${STUDIO_FONT_FILE_VARIABLE_PREFIX}${id}`
}

function family(variable: string, fallback: string): string {
  return `var(${variable}), ${fallback}`
}

function bundled(id: string, name: string, fallback: string, weights: readonly HeadingWeight[]): StudioFont {
  return { id, name, role: 'text', family: family(studioFontFileVariable(id), fallback), weights, licence: LICENCE }
}

/** Every font of the list, as the web paints it. */
export const STUDIO_WEB_FONTS: readonly StudioFont[] = [
  { id: 'geist', name: 'Geist', role: 'text', family: family('--font-geist-sans', SANS_FALLBACK), weights: [400, 500, 600], licence: LICENCE },
  { id: 'newsreader', name: 'Newsreader', role: 'text', family: family('--font-newsreader', SERIF_FALLBACK), weights: [400, 500, 600], licence: LICENCE },
  bundled('instrument-serif', 'Instrument Serif', SERIF_FALLBACK, [400]),
  bundled('bricolage-grotesque', 'Bricolage Grotesque', SANS_FALLBACK, [700]),
  bundled('outfit', 'Outfit', SANS_FALLBACK, [600, 700]),
  bundled('nunito', 'Nunito', SANS_FALLBACK, [400, 700]),
  bundled('fredoka', 'Fredoka', SANS_FALLBACK, [600]),
  bundled('rajdhani', 'Rajdhani', SANS_FALLBACK, [500, 600, 700]),
  bundled('chakra-petch', 'Chakra Petch', SANS_FALLBACK, [500, 600]),
  { id: 'geist-mono', name: 'Geist Mono', role: 'mono', family: family('--font-geist-mono', MONO_FALLBACK), weights: [400, 500, 600], licence: LICENCE },
  { id: 'jetbrains-mono', name: 'JetBrains Mono', role: 'mono', family: family(studioFontFileVariable('jetbrains-mono'), MONO_FALLBACK), weights: [400, 700], licence: LICENCE },
]

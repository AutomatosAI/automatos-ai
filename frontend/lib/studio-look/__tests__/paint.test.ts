// @vitest-environment node
/**
 * PRD-301 US-202, US-204 — what a Studio look puts on <html>, and the gate everything painted passes.
 *
 * - With `colours: null` (Studio's own colours) no colour token is set: globals.css paints them.
 * - The look's other properties: the font list's families, the heading weight, the radius in px, the
 *   border width, the four shadows (offset: hard, in the text colour; none: an empty shadow Tailwind's
 *   ring list still accepts), the density multiplier; and its two attributes.
 * - safe.ts drops any name a look never sets and any value not of its name's own shape, and anything
 *   that could end a declaration or a <style>, so the first paint's stylesheet is only checked text.
 * - Tailwind's own shadows are tailwind.config.ts's fallbacks, so an unset look draws today's shadows.
 */
import { readFileSync } from 'fs'
import path from 'path'
import { describe, expect, it } from 'vitest'

import { STUDIO_LOOK_SCHEMA, type StudioLook } from '../contract'
import { STUDIO_WEB_FONTS } from '../fonts'
import { studioLookAttributes, studioLookStyleText, studioLookVars } from '../paint'
import { sanitizeStudioLookAttributes, sanitizeStudioLookVars, STUDIO_COLOUR_TOKEN_NAMES, STUDIO_LOOK_VAR_NAMES } from '../safe'
import { deriveStudioTokens, STUDIO_OWN_COLOURS } from '../tokens'
import {
  DENSITY_COMPACT,
  LOOK_BORDER_WIDTH,
  LOOK_FONT_BODY,
  LOOK_FONT_CODE,
  LOOK_FONT_HEADING,
  LOOK_HEADING_CASE_ATTRIBUTE,
  LOOK_HEADING_WEIGHT,
  LOOK_MOTION_ATTRIBUTE,
  LOOK_RADIUS,
  LOOK_SHADOW,
  LOOK_SHADOW_LG,
  LOOK_SPACE,
  NO_SHADOW,
  SHADOW_VARS,
  TAILWIND_SHADOWS,
} from '../values'

const FRONTEND = path.resolve(__dirname, '../../..')

const PLAIN: StudioLook = {
  schema: STUDIO_LOOK_SCHEMA,
  preset: 'studio',
  colours: null,
  fonts: { body: 'outfit', heading: 'instrument-serif', code: 'jetbrains-mono', headingWeight: 400, headingCase: 'uppercase' },
  shape: { radius: 4, borderWidth: 2, shadow: 'offset' },
  density: 'compact',
  motion: 'reduced',
}

function familyOf(id: string): string {
  const font = STUDIO_WEB_FONTS.find((entry) => entry.id === id)
  expect(font, id).toBeDefined()
  return font?.family ?? ''
}

describe('studioLookVars', () => {
  it('sets no colour token when the colours are Studio’s own (null)', () => {
    for (const tone of ['light', 'dark'] as const) {
      const vars = studioLookVars(PLAIN, tone, STUDIO_WEB_FONTS)
      expect(Object.keys(vars).filter((name) => STUDIO_COLOUR_TOKEN_NAMES.includes(name))).toEqual([])
    }
  })

  it('sets the fonts, the weight, the shape and the density', () => {
    const vars = studioLookVars(PLAIN, 'light', STUDIO_WEB_FONTS)
    expect(vars).toMatchObject({
      [LOOK_FONT_BODY]: familyOf('outfit'),
      [LOOK_FONT_HEADING]: familyOf('instrument-serif'),
      [LOOK_FONT_CODE]: familyOf('jetbrains-mono'),
      [LOOK_HEADING_WEIGHT]: '400',
      [LOOK_RADIUS]: '4px',
      [LOOK_BORDER_WIDTH]: '2px',
      [LOOK_SPACE]: DENSITY_COMPACT,
    })
    expect(vars[LOOK_SHADOW]).toBe('2px 2px 0 0 hsl(var(--foreground))')
    expect(Object.keys(vars).every((name) => STUDIO_LOOK_VAR_NAMES.includes(name))).toBe(true)
  })

  it('paints no shadow as an empty one, never `none` (it would void the focus rings)', () => {
    const vars = studioLookVars({ ...PLAIN, shape: { ...PLAIN.shape, shadow: 'none' } }, 'dark', STUDIO_WEB_FONTS)
    SHADOW_VARS.forEach((name) => expect(vars[name]).toBe(NO_SHADOW))
  })

  it("sets a tone's own tokens when the look has colours", () => {
    const colours = { ...STUDIO_OWN_COLOURS, tokens: deriveStudioTokens(STUDIO_OWN_COLOURS.light, STUDIO_OWN_COLOURS.dark) }
    const look = { ...PLAIN, colours }
    expect(studioLookVars(look, 'light', STUDIO_WEB_FONTS)['--background']).toBe(colours.tokens.light['--background'])
    expect(studioLookVars(look, 'dark', STUDIO_WEB_FONTS)['--background']).toBe(colours.tokens.dark['--background'])
  })

  it('leaves out a font the list lacks, or one in the wrong place (a mono body, a text code font)', () => {
    const look = { ...PLAIN, fonts: { ...PLAIN.fonts, body: 'not-a-font', heading: 'geist-mono', code: 'geist' } }
    const vars = studioLookVars(look, 'light', STUDIO_WEB_FONTS)
    expect(vars).not.toHaveProperty(LOOK_FONT_BODY)
    expect(vars).not.toHaveProperty(LOOK_FONT_HEADING)
    expect(vars).not.toHaveProperty(LOOK_FONT_CODE)
  })

  it('sets the motion and heading case attributes', () => {
    expect(studioLookAttributes(PLAIN)).toEqual({ [LOOK_MOTION_ATTRIBUTE]: 'reduced', [LOOK_HEADING_CASE_ATTRIBUTE]: 'uppercase' })
  })
})

describe('safe.ts — only checked names and values reach <html>', () => {
  it('drops unknown names and values off their shape', () => {
    const kept = sanitizeStudioLookVars({
      '--background': '38 50% 92%',
      '--paper': 'hsl(0 0% 100%)',
      '--accent-2': 'hsl(15 76% 44% / 0.10)',
      '--made-up': '1px',
      '--foreground': 'red',
      [LOOK_RADIUS]: '99px',
      [LOOK_SHADOW_LG]: '0 0 9px red',
      [LOOK_FONT_BODY]: 'url(https://example.com/x.woff2)',
      [LOOK_FONT_HEADING]: '"Comic Sans", serif',
      [LOOK_FONT_CODE]: 'var(--x)}html{color:red',
      [LOOK_HEADING_WEIGHT]: '450',
    })
    expect(kept).toEqual({ '--background': '38 50% 92%', '--paper': 'hsl(0 0% 100%)', '--accent-2': 'hsl(15 76% 44% / 0.10)' })
  })

  it('drops anything that is not a string or would end the <style>', () => {
    expect(sanitizeStudioLookVars({ '--background': 1, '--card': '0 0% 100%</style><script>' })).toEqual({})
    expect(sanitizeStudioLookVars(null)).toEqual({})
    expect(sanitizeStudioLookVars(['--background'])).toEqual({})
  })

  it('keeps only the two attributes, with their listed words', () => {
    expect(sanitizeStudioLookAttributes({ [LOOK_MOTION_ATTRIBUTE]: 'off', [LOOK_HEADING_CASE_ATTRIBUTE]: 'shout', onclick: 'x' })).toEqual({
      [LOOK_MOTION_ATTRIBUTE]: 'off',
    })
  })

  it('passes every family of the web’s font list', () => {
    STUDIO_WEB_FONTS.forEach((font) => expect(sanitizeStudioLookVars({ [LOOK_FONT_BODY]: font.family })).toEqual({ [LOOK_FONT_BODY]: font.family }))
  })
})

describe('studioLookStyleText — the first paint’s stylesheet', () => {
  it('writes each tone under its selector, with no character that could end the element', () => {
    const colours = { ...STUDIO_OWN_COLOURS, tokens: deriveStudioTokens(STUDIO_OWN_COLOURS.light, STUDIO_OWN_COLOURS.dark) }
    const css = studioLookStyleText({ ...PLAIN, colours }, STUDIO_WEB_FONTS)
    expect(css.startsWith('html.studio{')).toBe(true)
    expect(css).toContain('}html.studio.dark{')
    expect(css).not.toMatch(/[<>"'\\]/)
    expect(css).toContain(`--background:${colours.tokens.dark['--background']};`)
  })
})

describe("tailwind.config.ts falls back to Tailwind's own values", () => {
  const config = readFileSync(path.join(FRONTEND, 'tailwind.config.ts'), 'utf8')

  it('reads each shadow from its variable, with the value soft paints as the fallback', () => {
    Object.entries(TAILWIND_SHADOWS).forEach(([name, value]) => expect(config).toContain(`'var(${name}, ${value})'`))
  })

  it('reads the border width from its variable, 1px when unset', () => {
    expect(config).toContain(`DEFAULT: 'var(${LOOK_BORDER_WIDTH}, 1px)'`)
  })
})

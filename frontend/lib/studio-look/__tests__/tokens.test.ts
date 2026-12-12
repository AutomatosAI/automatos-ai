// @vitest-environment node
/**
 * PRD-301 US-201 (§4.1, §4.4, §4.5) — a Studio look's ten colours become Studio's tokens through look-kit's
 * lookToStudioTokens, and the editor's check holds them to AA.
 *
 * - STUDIO_OWN_COLOURS are globals.css's own `.studio` and `.studio.dark` values, read from the file.
 * - Derived from them, the base tokens are those same colours: `--background`, `--foreground`, `--card`,
 *   `--border`, and `--primary` (the accent reads on every text fill as it is, so studioAccent keeps it).
 * - Studio's own colours pass every text and mark pair; its hairline border (tan on cream, 1.3:1 Light)
 *   is under the 3:1 a drawn border needs, so with a border width above 0 the check names the border
 *   in both tones and nothing else. That is what the rule of §4.5 says of today's Studio.
 * - A failing pair names the colour to change and the pair; readableFix's answer passes, on the same hue.
 */
import { readFileSync } from 'fs'
import path from 'path'
import { describe, expect, it } from 'vitest'

import { cssRules } from '@/lib/__tests__/css-cascade'
import { contrastRatio } from '@/lib/look-kit/contrast'
import { hexToHsl, tripletToHex } from '@/lib/look-kit/hsl'
import { MOBILE_AA_TEXT, MOBILE_AA_UI, MOBILE_TOKEN_NAMES } from '@/lib/theme-host/mobile-manifest'

import { checkStudioColours, LOW_CONTRAST, MISSING_TOKEN, readableFix, TOKEN_NOT_BOUND } from '../check'
import { STUDIO_TONES, type StudioColours, type StudioTone, type StudioToneColours } from '../contract'
import { STUDIO_COLOUR_TOKEN_NAMES } from '../safe'
import { deriveStudioTokens, STUDIO_DESTRUCTIVE, STUDIO_OWN_COLOURS } from '../tokens'

const FRONTEND = path.resolve(__dirname, '../../..')
const GLOBALS = readFileSync(path.join(FRONTEND, 'app/globals.css'), 'utf8')
/** The rules each Studio tone's <html> matches, lowest precedence first (status-tokens.test.ts reads them so). */
const TONE_SELECTORS: Readonly<Record<StudioTone, readonly string[]>> = {
  light: ['.studio'],
  dark: ['.studio', '.studio.dark'],
}
/** Each base token and the colour of the five it is. */
const BASE_TOKENS: readonly (readonly [string, keyof StudioToneColours])[] = [
  ['--background', 'background'],
  ['--card', 'surface'],
  ['--foreground', 'text'],
  ['--border', 'border'],
  ['--primary', 'accent'],
]

function pairsOf(body: string): [string, string][] {
  return body.split(';').flatMap((part): [string, string][] => {
    const colon = part.indexOf(':')
    return colon > 0 ? [[part.slice(0, colon).trim(), part.slice(colon + 1).trim()]] : []
  })
}

/** The custom properties globals.css declares for a tone, a later rule winning. */
function declared(tone: StudioTone): Readonly<Record<string, string>> {
  const rules = cssRules(GLOBALS)
  const bodies = TONE_SELECTORS[tone].flatMap((selector) => rules.filter((rule) => rule.selectors.includes(selector)).map((rule) => rule.body))
  return Object.fromEntries(bodies.flatMap(pairsOf).filter(([name]) => name.startsWith('--')))
}

function hexOf(triplet: string | undefined): string {
  expect(triplet).toBeDefined()
  return tripletToHex(triplet as string).toLowerCase()
}

function studioOwn(): StudioColours {
  return { ...STUDIO_OWN_COLOURS, tokens: deriveStudioTokens(STUDIO_OWN_COLOURS.light, STUDIO_OWN_COLOURS.dark) }
}

describe("STUDIO_OWN_COLOURS — globals.css's own Studio colours", () => {
  it.each(STUDIO_TONES)('%s: background, surface, text, border and accent are .studio’s tokens, as #rrggbb', (tone) => {
    const css = declared(tone)
    BASE_TOKENS.forEach(([name, field]) => expect({ name, hex: STUDIO_OWN_COLOURS[tone][field] }).toEqual({ name, hex: hexOf(css[name]) }))
  })

  it.each(STUDIO_TONES)("%s: the error colour is Studio's own --destructive", (tone) => {
    expect(STUDIO_DESTRUCTIVE[tone]).toBe(hexOf(declared(tone)['--destructive']))
  })

  it('writes every colour as lower-case #rrggbb', () => {
    STUDIO_TONES.forEach((tone) => Object.values(STUDIO_OWN_COLOURS[tone]).forEach((hex) => expect(hex).toMatch(/^#[0-9a-f]{6}$/)))
  })
})

describe('deriveStudioTokens — one copy of the derivation, look-kit’s', () => {
  const tokens = deriveStudioTokens(STUDIO_OWN_COLOURS.light, STUDIO_OWN_COLOURS.dark)

  it.each(STUDIO_TONES)("%s: Studio's own colours give globals.css's own base tokens", (tone) => {
    const css = declared(tone)
    BASE_TOKENS.forEach(([name]) => expect({ name, hex: hexOf(tokens[tone][name]) }).toEqual({ name, hex: hexOf(css[name]) }))
  })

  it.each(STUDIO_TONES)('%s: sets every Studio token a look sets, the phone’s 24 among them', (tone) => {
    expect(Object.keys(tokens[tone]).sort()).toEqual([...STUDIO_COLOUR_TOKEN_NAMES].sort())
    MOBILE_TOKEN_NAMES.forEach((name) => expect(tokens[tone][name]).toMatch(/^\d/))
  })

  it.each(STUDIO_TONES)("%s: the status tokens stay Studio's own (PRD-268 K13)", (tone) => {
    const css = declared(tone)
    ;['--success', '--warning', '--info', '--running'].forEach((name) => expect({ name, value: tokens[tone][name] }).toEqual({ name, value: css[name] }))
  })
})

describe('checkStudioColours — §4.5, the mirror of the server’s check', () => {
  it("passes Studio's own colours when no border is drawn", () => {
    expect(checkStudioColours(studioOwn(), 0)).toEqual([])
  })

  it("names Studio's own hairline border, and only it, when a border is drawn", () => {
    const errors = checkStudioColours(studioOwn(), 1)
    expect(errors.map((error) => [error.code, error.path])).toEqual([
      [LOW_CONTRAST, 'colours.light.border'],
      [LOW_CONTRAST, 'colours.dark.border'],
    ])
    errors.forEach((error) => expect(error.pair?.needed).toBe(MOBILE_AA_UI))
  })

  it('names the text when it does not read on the page, with the pair measured', () => {
    const light = { ...STUDIO_OWN_COLOURS.light, text: '#c8c0b0' }
    const colours: StudioColours = { light, dark: STUDIO_OWN_COLOURS.dark, tokens: deriveStudioTokens(light, STUDIO_OWN_COLOURS.dark) }
    const errors = checkStudioColours(colours, 0)
    const text = errors.find((error) => error.path === 'colours.light.text' && error.message.includes('--foreground on --background'))
    expect(text).toMatchObject({ code: LOW_CONTRAST, pair: { foreground: '#c8c0b0', background: '#f5ede0', needed: MOBILE_AA_TEXT } })
    expect(text?.pair?.ratio).toBeLessThan(MOBILE_AA_TEXT)
    expect(errors.every((error) => error.path.startsWith('colours.light.'))).toBe(true)
  })

  it('refuses tokens that are not the colours they claim to come from, and missing ones', () => {
    const own = studioOwn()
    const light = { ...own.tokens.light, '--card': '0 0% 0%' }
    const dark = Object.fromEntries(Object.entries(own.tokens.dark).filter(([name]) => name !== '--ring'))
    const errors = checkStudioColours({ ...own, tokens: { light, dark } }, 0)
    expect(errors).toContainEqual(expect.objectContaining({ code: TOKEN_NOT_BOUND, path: 'colours.light.surface' }))
    expect(errors).toContainEqual(expect.objectContaining({ code: MISSING_TOKEN, path: 'colours.tokens.dark.--ring' }))
  })
})

describe('readableFix — the nearest colour on the same hue that passes', () => {
  const CASES: readonly (readonly [string, string, number])[] = [
    ['#c8c0b0', '#f5ede0', MOBILE_AA_TEXT],
    ['#dbd1bd', '#f5ede0', MOBILE_AA_UI],
    ['#3e3832', '#1a1714', MOBILE_AA_UI],
    ['#2a6fdb', '#0b1020', MOBILE_AA_TEXT],
    ['#7f7f7f', '#808080', MOBILE_AA_TEXT],
  ]

  it.each(CASES)('%s on %s at %s:1', (foreground, background, need) => {
    const fixed = readableFix(foreground, background, need)
    expect(fixed).toMatch(/^#[0-9a-f]{6}$/)
    expect(contrastRatio(fixed, background)).toBeGreaterThanOrEqual(need)
  })

  it('keeps the hue of a coloured pick', () => {
    const fixed = readableFix('#2a6fdb', '#0b1020', MOBILE_AA_TEXT)
    expect(Math.abs(hexToHsl(fixed).h - hexToHsl('#2a6fdb').h)).toBeLessThan(2)
  })

  it('returns a colour that already reads unchanged', () => {
    expect(readableFix('#1A1714', '#f5ede0', MOBILE_AA_TEXT)).toBe('#1a1714')
  })
})

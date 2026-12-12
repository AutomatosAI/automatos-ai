import { contrastRatio } from '@/lib/look-kit/contrast'
import { hexToHsl, hslToHex, parseTriplet, tripletToHex } from '@/lib/look-kit/hsl'
import {
  MOBILE_AA_TEXT,
  MOBILE_AA_UI,
  MOBILE_CONTRAST_PAIRS,
  type MobileContrastPair,
} from '@/lib/theme-host/mobile-manifest'

import {
  STUDIO_TONES,
  type StudioColourField,
  type StudioColours,
  type StudioLookError,
  type StudioTokenMap,
  type StudioTone,
} from './contract'

/**
 * PRD-301 §4.5 — "never unreadable", the TypeScript mirror of the server's check, which the editor runs
 * as a person picks. For each tone it measures the derived tokens:
 *
 * - every pair of the phone's MOBILE_CONTRAST_PAIRS, a text pair at MOBILE_AA_TEXT and a mark at MOBILE_AA_UI;
 * - the faded text on the page and on a card (§4.5 "faded text on both"), at MOBILE_AA_TEXT;
 * - the border on the page at MOBILE_AA_UI, when the look's border width is above 0.
 *
 * It also holds the base tokens to the colours they claim to come from (`--background` is the background,
 * `--foreground` the text, `--card` the surface, `--border` the border), as the server does. Each error
 * names the colour a person changes to fix it (`colours.light.text`) and, for contrast, the pair measured
 * (its two colours as #rrggbb, the ratio and what it needed). readableFix offers the fix.
 */

export const LOW_CONTRAST = 'LOW_CONTRAST'
export const MISSING_TOKEN = 'MISSING_TOKEN'
export const TOKEN_NOT_BOUND = 'TOKEN_NOT_BOUND'

/** §4.5 "faded text on both": the secondary text on the page and on a card. */
const FADED_TEXT_PAIRS: readonly MobileContrastPair[] = [
  ['--muted-foreground', '--background', 'text'],
  ['--muted-foreground', '--card', 'text'],
]
/** Measured only when the look draws borders. */
const BORDER_PAIR: MobileContrastPair = ['--border', '--background', 'ui']

/** The colour a person changes when a token fails: the one it is derived from. */
const TOKEN_FIELD: Readonly<Record<string, StudioColourField>> = {
  '--background': 'background',
  '--foreground': 'text',
  '--card': 'surface',
  '--card-foreground': 'text',
  '--popover': 'surface',
  '--popover-foreground': 'text',
  '--secondary': 'background',
  '--secondary-foreground': 'text',
  '--muted': 'surface',
  '--muted-foreground': 'text',
  '--primary': 'accent',
  '--primary-foreground': 'accent',
  '--ring': 'accent',
  '--accent': 'background',
  '--accent-foreground': 'background',
  '--destructive': 'background',
  '--destructive-foreground': 'background',
  '--border': 'border',
}
const DEFAULT_FIELD: StudioColourField = 'text'

/** The base tokens and the colour each must be. */
const BOUND_TOKENS: readonly (readonly [string, StudioColourField])[] = [
  ['--background', 'background'],
  ['--foreground', 'text'],
  ['--card', 'surface'],
  ['--border', 'border'],
]

const RATIO_DECIMALS = 2
/** readableFix aims this far above what is needed, so a later rounding never lands under it. */
export const FIX_MARGIN = 0.05
/** readableFix walks the lightness in steps of this many percent. */
export const FIX_STEP_PERCENT = 0.5
const LIGHTNESS_MAX = 100
const BLACK = '#000000'
const WHITE = '#ffffff'

function needed(kind: MobileContrastPair[2]): number {
  return kind === 'text' ? MOBILE_AA_TEXT : MOBILE_AA_UI
}

function fieldPath(tone: StudioTone, field: StudioColourField): string {
  return `colours.${tone}.${field}`
}

/** A token as #rrggbb, or null when it is missing or not an `H S% L%` triplet. */
function tokenHex(tokens: StudioTokenMap | undefined, name: string): string | null {
  const value = tokens !== undefined && Object.prototype.hasOwnProperty.call(tokens, name) ? tokens[name] : undefined
  if (typeof value !== 'string') return null
  try {
    parseTriplet(value)
  } catch {
    return null // not a triplet: reported as a missing token by the caller
  }
  return tripletToHex(value).toLowerCase()
}

function missing(tone: StudioTone, name: string): StudioLookError {
  return { code: MISSING_TOKEN, path: `colours.tokens.${tone}.${name}`, message: `${tone}: ${name} is missing or isn't an "H S% L%" triplet.` }
}

function pairError(tone: StudioTone, pair: MobileContrastPair, tokens: StudioTokenMap | undefined): StudioLookError[] {
  const [front, back, kind] = pair
  const foreground = tokenHex(tokens, front)
  const background = tokenHex(tokens, back)
  if (foreground === null) return [missing(tone, front)]
  if (background === null) return [missing(tone, back)]
  const ratio = contrastRatio(foreground, background)
  const need = needed(kind)
  if (ratio >= need) return []
  const shown = ratio.toFixed(RATIO_DECIMALS)
  return [{
    code: LOW_CONTRAST,
    path: fieldPath(tone, TOKEN_FIELD[front] ?? DEFAULT_FIELD),
    message: `${tone}: ${front} on ${back} is ${shown}:1, under ${need}:1.`,
    pair: { foreground, background, ratio: Number(shown), needed: need },
  }]
}

function boundErrors(colours: StudioColours, tone: StudioTone): StudioLookError[] {
  const tokens = colours.tokens?.[tone]
  return BOUND_TOKENS.flatMap(([name, field]) => {
    const hex = tokenHex(tokens, name)
    if (hex === null) return [missing(tone, name)]
    if (hex === colours[tone][field].toLowerCase()) return []
    return [{ code: TOKEN_NOT_BOUND, path: fieldPath(tone, field), message: `${tone}: ${name} isn't the ${field} colour.` }]
  })
}

function toneErrors(colours: StudioColours, tone: StudioTone, borderWidth: number): StudioLookError[] {
  const tokens = colours.tokens?.[tone]
  const pairs = [...MOBILE_CONTRAST_PAIRS, ...FADED_TEXT_PAIRS, ...(borderWidth > 0 ? [BORDER_PAIR] : [])]
  const contrast = pairs.flatMap((pair) => pairError(tone, pair, tokens))
  return [...boundErrors(colours, tone), ...contrast]
}

/** Every reason a look's colours (with their tokens) may not be saved; none when it reads in both tones. */
export function checkStudioColours(colours: StudioColours, borderWidth: number): StudioLookError[] {
  return STUDIO_TONES.flatMap((tone) => toneErrors(colours, tone, borderWidth))
}

/** The lightness, from the colour's own outward in FIX_STEP_PERCENT steps both ways, nearest first. */
function lightnessSteps(start: number): number[] {
  const steps: number[] = []
  for (let offset = FIX_STEP_PERCENT; offset <= LIGHTNESS_MAX; offset += FIX_STEP_PERCENT) {
    steps.push(start - offset, start + offset)
  }
  return steps.filter((lightness) => lightness >= 0 && lightness <= LIGHTNESS_MAX)
}

function nearestPassing(foreground: string, background: string, target: number): string | null {
  const { h, s, l } = hexToHsl(foreground)
  for (const lightness of lightnessSteps(l)) {
    const candidate = hslToHex({ h, s, l: lightness })
    if (contrastRatio(candidate, background) >= target) return candidate.toLowerCase()
  }
  return null
}

/**
 * The nearest colour along `foreground`'s hue (same hue and saturation, lightness moved the least) that
 * reads at `needed` on `background`, aimed FIX_MARGIN above it; `foreground` itself when it already reads;
 * black or white, whichever reads better, when no lightness of that hue does. Lower case #rrggbb.
 */
export function readableFix(foreground: string, background: string, need: number): string {
  if (contrastRatio(foreground, background) >= need) return foreground.toLowerCase()
  const fixed = nearestPassing(foreground, background, need + FIX_MARGIN) ?? nearestPassing(foreground, background, need)
  if (fixed !== null) return fixed
  return contrastRatio(BLACK, background) >= contrastRatio(WHITE, background) ? BLACK : WHITE
}

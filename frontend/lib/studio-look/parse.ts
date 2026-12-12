import {
  BORDER_WIDTHS,
  DENSITIES,
  HEADING_CASES,
  HEADING_WEIGHTS,
  MOTIONS,
  RADIUS_MAX,
  RADIUS_MIN,
  SHADOWS,
  STUDIO_COLOUR_FIELDS,
  STUDIO_LOOK_SCHEMA,
  type ResolvedStudioLook,
  type StudioColours,
  type StudioFonts,
  type StudioLook,
  type StudioLookSource,
  type StudioShape,
  type StudioTokenMap,
  type StudioTone,
  type StudioToneColours,
} from './contract'
import { deriveStudioTokens } from './tokens'

/**
 * PRD-301 — a Studio look read where it enters the browser or the root layout: the resolved route's answer
 * (the hook and the first paint) and the cookie copy. Strict: anything off the contract is no look
 * (null), never half a look. The painter checks every value again before it paints (safe.ts).
 */

type JsonRecord = Readonly<Record<string, unknown>>

const HEX = /^#[0-9a-f]{6}$/i
const ID = /^[A-Za-z0-9_-]{1,64}$/
const SOURCES: readonly StudioLookSource[] = ['studio', 'workspace', 'mine']
const SOURCE_GROUPS = ['colours', 'fonts', 'shape', 'density', 'motion'] as const

function isRecord(value: unknown): value is JsonRecord {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function own(record: JsonRecord, key: string): unknown {
  return Object.prototype.hasOwnProperty.call(record, key) ? record[key] : undefined
}

function oneOf<T>(list: readonly T[], value: unknown): value is T {
  return (list as readonly unknown[]).includes(value)
}

function toneColours(value: unknown): StudioToneColours | null {
  if (!isRecord(value)) return null
  const entries = STUDIO_COLOUR_FIELDS.map((field) => [field, own(value, field)] as const)
  if (!entries.every(([, hex]) => typeof hex === 'string' && HEX.test(hex))) return null
  return Object.fromEntries(entries.map(([field, hex]) => [field, (hex as string).toLowerCase()])) as StudioToneColours
}

function tokenMap(value: unknown): StudioTokenMap | null {
  if (!isRecord(value)) return null
  const names = Object.keys(value)
  return names.every((name) => typeof value[name] === 'string') ? (value as StudioTokenMap) : null
}

/** Both tones' token maps, or null. */
export function parseToneTokens(value: unknown): Readonly<Record<StudioTone, StudioTokenMap>> | null {
  if (!isRecord(value)) return null
  const light = tokenMap(own(value, 'light'))
  const dark = tokenMap(own(value, 'dark'))
  return light === null || dark === null ? null : { light, dark }
}

/** The ten colours with the tokens they carry (the network's look). */
function coloursWithTokens(value: unknown): StudioColours | null | undefined {
  if (value === null) return null
  if (!isRecord(value)) return undefined
  const light = toneColours(own(value, 'light'))
  const dark = toneColours(own(value, 'dark'))
  const tokens = parseToneTokens(own(value, 'tokens'))
  return light === null || dark === null || tokens === null ? undefined : { light, dark, tokens }
}

/** The ten colours alone, their tokens derived here (the cookie copy keeps no tokens). */
function coloursDerived(value: unknown): StudioColours | null | undefined {
  if (value === null) return null
  if (!isRecord(value)) return undefined
  const light = toneColours(own(value, 'light'))
  const dark = toneColours(own(value, 'dark'))
  return light === null || dark === null ? undefined : { light, dark, tokens: deriveStudioTokens(light, dark) }
}

function fonts(value: unknown): StudioFonts | null {
  if (!isRecord(value)) return null
  const [body, heading, code] = ['body', 'heading', 'code'].map((key) => own(value, key))
  const headingWeight = own(value, 'headingWeight')
  const headingCase = own(value, 'headingCase')
  const ids = [body, heading, code].every((id) => typeof id === 'string' && ID.test(id))
  if (!ids || !oneOf(HEADING_WEIGHTS, headingWeight) || !oneOf(HEADING_CASES, headingCase)) return null
  return { body: body as string, heading: heading as string, code: code as string, headingWeight, headingCase }
}

function shape(value: unknown): StudioShape | null {
  if (!isRecord(value)) return null
  const radius = own(value, 'radius')
  const borderWidth = own(value, 'borderWidth')
  const shadow = own(value, 'shadow')
  const radiusOk = typeof radius === 'number' && Number.isInteger(radius) && radius >= RADIUS_MIN && radius <= RADIUS_MAX
  if (!radiusOk || !oneOf(BORDER_WIDTHS, borderWidth) || !oneOf(SHADOWS, shadow)) return null
  return { radius: radius as number, borderWidth, shadow }
}

function lookWith(value: unknown, colours: (value: unknown) => StudioColours | null | undefined): StudioLook | null {
  if (!isRecord(value) || own(value, 'schema') !== STUDIO_LOOK_SCHEMA) return null
  const preset = own(value, 'preset')
  const parsed = { colours: colours(own(value, 'colours')), fonts: fonts(own(value, 'fonts')), shape: shape(own(value, 'shape')) }
  const density = own(value, 'density')
  const motion = own(value, 'motion')
  if (typeof preset !== 'string' || !ID.test(preset) || parsed.colours === undefined) return null
  if (parsed.fonts === null || parsed.shape === null || !oneOf(DENSITIES, density) || !oneOf(MOTIONS, motion)) return null
  return { schema: STUDIO_LOOK_SCHEMA, preset, colours: parsed.colours, fonts: parsed.fonts, shape: parsed.shape, density, motion }
}

/** A look as the routes answer it (colours with their tokens), or null when it isn't one. */
export function parseStudioLook(value: unknown): StudioLook | null {
  return lookWith(value, coloursWithTokens)
}

/** A look kept without its tokens (the cookie copy), its tokens derived again; null when it isn't one. */
export function parseStoredStudioLook(value: unknown): StudioLook | null {
  return lookWith(value, coloursDerived)
}

/** A look without its tokens, for the cookie copy: the tokens are derived again when it is read. */
export function storedStudioLook(look: StudioLook): unknown {
  return { ...look, colours: look.colours === null ? null : { light: look.colours.light, dark: look.colours.dark } }
}

function sources(value: unknown): ResolvedStudioLook['sources'] | null {
  if (!isRecord(value)) return null
  const entries = SOURCE_GROUPS.map((group) => [group, own(value, group)] as const)
  if (!entries.every(([, source]) => oneOf(SOURCES, source))) return null
  return Object.fromEntries(entries) as ResolvedStudioLook['sources']
}

/** GET /api/themes/studio-look/resolved's answer, or null when it is off the contract. */
export function parseResolvedStudioLook(value: unknown): ResolvedStudioLook | null {
  if (!isRecord(value) || own(value, 'schema') !== STUDIO_LOOK_SCHEMA) return null
  const rawLook = own(value, 'look')
  const look = rawLook === null ? null : parseStudioLook(rawLook)
  const rawTokens = own(value, 'tokens')
  const tokens = rawTokens === null ? null : parseToneTokens(rawTokens)
  const parsedSources = sources(own(value, 'sources'))
  if ((rawLook !== null && look === null) || (rawTokens !== null && tokens === null) || parsedSources === null) return null
  return { schema: STUDIO_LOOK_SCHEMA, look, sources: parsedSources, tokens }
}

import { STUDIO_STATUS_TOKEN_NAMES } from '@/lib/look-kit/studio-tokens'
import { isBootValue } from '@/lib/theme-host/css-value'
import { MOBILE_TOKEN_NAMES } from '@/lib/theme-host/mobile-manifest'

import { BORDER_WIDTHS, HEADING_CASES, HEADING_WEIGHTS, MOTIONS, RADIUS_MAX, RADIUS_MIN } from './contract'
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
  SHADOW_VARS,
  STUDIO_LOOK_SHAPE_VAR_NAMES,
} from './values'

/**
 * PRD-301 §4.4 — what a Studio look may put on <html>, checked name by name and value by value. The
 * painter, the first paint's <style> and the cookie copy all go through it, so nothing from the network
 * or a cookie is painted as it came: only a known name, with a value of that name's own shape (a
 * triplet, a pre-wrapped alias, a font variable with generic fallbacks, a listed weight, whole px in
 * range, one of the fixed shadow and density values), that also passes the first paint's value gate
 * (css-value.ts isBootValue: no quotes, no URL, nothing that could end a declaration or a <style>).
 */

/** The pre-wrapped aliases lookToStudioTokens writes (`hsl(…)`; `--accent-2` with an alpha). */
export const STUDIO_ALIAS_TOKEN_NAMES: readonly string[] = ['--paper', '--bg-1', '--bg-2', '--fg', '--fg-2', '--fg-3', '--border-2', '--accent-2']
/** Every Studio token a look's colours set: the phone's triplet tokens, the status tokens and the aliases. */
export const STUDIO_COLOUR_TOKEN_NAMES: readonly string[] = [...MOBILE_TOKEN_NAMES, ...STUDIO_STATUS_TOKEN_NAMES, ...STUDIO_ALIAS_TOKEN_NAMES]
/** Every custom property a Studio look may set. */
export const STUDIO_LOOK_VAR_NAMES: readonly string[] = [...STUDIO_COLOUR_TOKEN_NAMES, ...STUDIO_LOOK_SHAPE_VAR_NAMES]

const NUMBER = String.raw`\d{1,3}(?:\.\d{1,2})?`
const TRIPLET = `${NUMBER} ${NUMBER}% ${NUMBER}%`
const TRIPLET_PATTERN = new RegExp(`^${TRIPLET}$`)
const ALIAS_PATTERN = new RegExp(`^hsl\\(${TRIPLET}(?: / [01]?\\.\\d{1,2})?\\)$`)
/** `var(--a-font), generic, generic`: a variable and up to four bare family names (fonts.ts writes no other kind). */
const FONT_FAMILY_PATTERN = /^var\(--[a-z0-9-]{1,64}\)(?:, [A-Za-z][A-Za-z-]{0,31}){0,4}$/
const PX_PATTERN = /^(\d{1,2})px$/

const TRIPLET_NAMES = new Set([...MOBILE_TOKEN_NAMES, ...STUDIO_STATUS_TOKEN_NAMES])
const ALIAS_NAMES = new Set(STUDIO_ALIAS_TOKEN_NAMES)
const FONT_NAMES = new Set([LOOK_FONT_BODY, LOOK_FONT_HEADING, LOOK_FONT_CODE])
const SHADOW_NAMES = new Set<string>(SHADOW_VARS)
const SHADOW_VALUE_SET = new Set(Object.values(SHADOW_VALUES).flatMap((set) => Object.values(set)))
const WEIGHT_VALUES = new Set(HEADING_WEIGHTS.map(String))
const SPACE_VALUES = new Set(Object.values(DENSITY_SPACE))
const BORDER_WIDTH_VALUES = new Set(BORDER_WIDTHS.map((width) => `${width}px`))
const ATTRIBUTE_VALUES: Readonly<Record<string, ReadonlySet<string>>> = {
  [LOOK_MOTION_ATTRIBUTE]: new Set(MOTIONS),
  [LOOK_HEADING_CASE_ATTRIBUTE]: new Set(HEADING_CASES),
}

function isRadius(value: string): boolean {
  const match = PX_PATTERN.exec(value)
  if (match === null) return false
  const px = Number(match[1])
  return px >= RADIUS_MIN && px <= RADIUS_MAX
}

/** The shape a value of `name` must have; false for a name no look sets. */
function hasOwnShape(name: string, value: string): boolean {
  if (TRIPLET_NAMES.has(name)) return TRIPLET_PATTERN.test(value)
  if (ALIAS_NAMES.has(name)) return ALIAS_PATTERN.test(value)
  if (FONT_NAMES.has(name)) return FONT_FAMILY_PATTERN.test(value)
  if (SHADOW_NAMES.has(name)) return SHADOW_VALUE_SET.has(value)
  if (name === LOOK_HEADING_WEIGHT) return WEIGHT_VALUES.has(value)
  if (name === LOOK_RADIUS) return isRadius(value)
  if (name === LOOK_BORDER_WIDTH) return BORDER_WIDTH_VALUES.has(value)
  if (name === LOOK_SPACE) return SPACE_VALUES.has(value)
  return false
}

/** True when a Studio look may set `name` to `value`. */
export function isStudioLookVar(name: string, value: unknown): value is string {
  return typeof value === 'string' && isBootValue(value) && hasOwnShape(name, value)
}

function isRecord(value: unknown): value is Readonly<Record<string, unknown>> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/** The entries of `vars` a Studio look may set; everything else dropped. */
export function sanitizeStudioLookVars(vars: unknown): Readonly<Record<string, string>> {
  if (!isRecord(vars)) return {}
  return Object.fromEntries(
    Object.keys(vars)
      .filter((name) => isStudioLookVar(name, vars[name]))
      .map((name) => [name, vars[name] as string]),
  )
}

/** The entries of `attributes` a Studio look may set on <html> (its motion and heading case); everything else dropped. */
export function sanitizeStudioLookAttributes(attributes: unknown): Readonly<Record<string, string>> {
  if (!isRecord(attributes)) return {}
  return Object.fromEntries(
    Object.keys(attributes)
      .filter((name) => {
        const value = attributes[name]
        const allowed = Object.prototype.hasOwnProperty.call(ATTRIBUTE_VALUES, name) ? ATTRIBUTE_VALUES[name] : undefined
        return allowed !== undefined && typeof value === 'string' && allowed.has(value)
      })
      .map((name) => [name, attributes[name] as string]),
  )
}

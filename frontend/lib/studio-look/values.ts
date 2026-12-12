import type { Density, Shadow } from './contract'

/**
 * PRD-301 §4.4 (US-202) — the CSS custom properties and <html> attributes a Studio look sets beside
 * Studio's colour tokens, and the fixed values it sets them to. Nothing else sets them: with no look,
 * every rule that reads one falls back to today's value (globals.css, tailwind.config.ts).
 */

export const LOOK_FONT_BODY = '--look-font-body'
export const LOOK_FONT_HEADING = '--look-font-heading'
export const LOOK_FONT_CODE = '--look-font-code'
export const LOOK_HEADING_WEIGHT = '--look-heading-weight'
/** Studio's own radius token (globals.css `.studio`), which tailwind.config.ts's borderRadius already reads. */
export const LOOK_RADIUS = '--radius'
export const LOOK_BORDER_WIDTH = '--look-border-width'
export const LOOK_SHADOW_SM = '--look-shadow-sm'
export const LOOK_SHADOW = '--look-shadow'
export const LOOK_SHADOW_MD = '--look-shadow-md'
export const LOOK_SHADOW_LG = '--look-shadow-lg'
export const LOOK_SPACE = '--look-space'

export const LOOK_MOTION_ATTRIBUTE = 'data-look-motion'
export const LOOK_HEADING_CASE_ATTRIBUTE = 'data-look-heading-case'
export const STUDIO_LOOK_ATTRIBUTE_NAMES: readonly string[] = [LOOK_MOTION_ATTRIBUTE, LOOK_HEADING_CASE_ATTRIBUTE]

export const SHADOW_VARS = [LOOK_SHADOW_SM, LOOK_SHADOW, LOOK_SHADOW_MD, LOOK_SHADOW_LG] as const
export type ShadowVar = (typeof SHADOW_VARS)[number]
type ShadowSet = Readonly<Record<ShadowVar, string>>

/**
 * No shadow. Not `none`: Tailwind's shadow utilities write `box-shadow: <ring offset>, <ring>, var(--tw-shadow)`,
 * and `none` inside that list makes the whole declaration invalid, which would take the focus rings with it.
 */
export const NO_SHADOW = '0 0 #0000'

/** Tailwind 3's own sm, DEFAULT, md and lg shadows: what `soft` paints, and tailwind.config.ts's fallbacks. */
export const TAILWIND_SHADOWS: ShadowSet = {
  [LOOK_SHADOW_SM]: '0 1px 2px 0 rgb(0 0 0 / 0.05)',
  [LOOK_SHADOW]: '0 1px 3px 0 rgb(0 0 0 / 0.1), 0 1px 2px -1px rgb(0 0 0 / 0.1)',
  [LOOK_SHADOW_MD]: '0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1)',
  [LOOK_SHADOW_LG]: '0 10px 15px -3px rgb(0 0 0 / 0.1), 0 4px 6px -4px rgb(0 0 0 / 0.1)',
}

/** Raised: each step deeper and darker than Tailwind's. */
const RAISED_SHADOWS: ShadowSet = {
  [LOOK_SHADOW_SM]: '0 2px 4px 0 rgb(0 0 0 / 0.08)',
  [LOOK_SHADOW]: '0 2px 6px 0 rgb(0 0 0 / 0.14), 0 1px 3px -1px rgb(0 0 0 / 0.12)',
  [LOOK_SHADOW_MD]: '0 8px 12px -2px rgb(0 0 0 / 0.14), 0 3px 6px -3px rgb(0 0 0 / 0.12)',
  [LOOK_SHADOW_LG]: '0 16px 24px -4px rgb(0 0 0 / 0.16), 0 6px 10px -6px rgb(0 0 0 / 0.12)',
}

/** The text colour, the token every tone sets, so an offset shadow follows Light and Dark. */
const OFFSET_COLOUR = 'hsl(var(--foreground))'

/** Offset: a hard shadow in the text colour, no blur, one more px per step. */
const OFFSET_SHADOWS: ShadowSet = {
  [LOOK_SHADOW_SM]: `1px 1px 0 0 ${OFFSET_COLOUR}`,
  [LOOK_SHADOW]: `2px 2px 0 0 ${OFFSET_COLOUR}`,
  [LOOK_SHADOW_MD]: `3px 3px 0 0 ${OFFSET_COLOUR}`,
  [LOOK_SHADOW_LG]: `4px 4px 0 0 ${OFFSET_COLOUR}`,
}

const NO_SHADOWS: ShadowSet = {
  [LOOK_SHADOW_SM]: NO_SHADOW,
  [LOOK_SHADOW]: NO_SHADOW,
  [LOOK_SHADOW_MD]: NO_SHADOW,
  [LOOK_SHADOW_LG]: NO_SHADOW,
}

export const SHADOW_VALUES: Readonly<Record<Shadow, ShadowSet>> = {
  none: NO_SHADOWS,
  soft: TAILWIND_SHADOWS,
  raised: RAISED_SHADOWS,
  offset: OFFSET_SHADOWS,
}

/** `--look-space`: the multiplier on the shared controls' padding and height (D9: never page layout). */
export const DENSITY_COMPACT = '0.85'
export const DENSITY_STANDARD = '1'
export const DENSITY_ROOMY = '1.15'
export const DENSITY_SPACE: Readonly<Record<Density, string>> = {
  compact: DENSITY_COMPACT,
  standard: DENSITY_STANDARD,
  roomy: DENSITY_ROOMY,
}

/** Every property a look sets that isn't a colour token. */
export const STUDIO_LOOK_SHAPE_VAR_NAMES: readonly string[] = [
  LOOK_FONT_BODY,
  LOOK_FONT_HEADING,
  LOOK_FONT_CODE,
  LOOK_HEADING_WEIGHT,
  LOOK_RADIUS,
  LOOK_BORDER_WIDTH,
  ...SHADOW_VARS,
  LOOK_SPACE,
]

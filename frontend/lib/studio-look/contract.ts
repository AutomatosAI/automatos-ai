/**
 * PRD-301 §4.1, §4.8 — Studio's own look as data (`automatos-studio-look/v1`), and the answers of its routes.
 *
 * The Python twin is `orchestrator/services/themes/studio_look.py`; both read the same limits from
 * `orchestrator/services/themes/data/studio_look_limits.json` in their tests, so the two can't drift.
 * A look is data only: colours as `#rrggbb`, fonts as ids of the bundled list, numbers and fixed words.
 * Never CSS, never a URL.
 *
 * Colours are one group per layer (PRD-301 D14 as amended): a layer that sets colours sets all ten
 * (five per tone) and carries the Studio tokens the browser derived from them
 * (lib/studio-look/tokens.ts, through look-kit's lookToStudioTokens). The server binds the base tokens
 * to the colours and holds every pair to AA (§4.5), so it never paints tokens it didn't check.
 */

export const STUDIO_LOOK_SCHEMA = 'automatos-studio-look/v1'
/** The reserved theme id the personal look is kept under in theme_looks (D13). */
export const STUDIO_LOOK_THEME_ID = 'automatos/studio'

export const STUDIO_COLOUR_FIELDS = ['accent', 'background', 'surface', 'text', 'border'] as const
export type StudioColourField = (typeof STUDIO_COLOUR_FIELDS)[number]
export const STUDIO_TONES = ['light', 'dark'] as const
export type StudioTone = (typeof STUDIO_TONES)[number]

export const HEADING_WEIGHTS = [400, 500, 600, 700] as const
export type HeadingWeight = (typeof HEADING_WEIGHTS)[number]
export const HEADING_CASES = ['as-written', 'uppercase', 'small-caps'] as const
export type HeadingCase = (typeof HEADING_CASES)[number]
export const RADIUS_MIN = 0
export const RADIUS_MAX = 24
export const BORDER_WIDTHS = [0, 1, 2, 3] as const
export type BorderWidth = (typeof BORDER_WIDTHS)[number]
export const SHADOWS = ['none', 'soft', 'raised', 'offset'] as const
export type Shadow = (typeof SHADOWS)[number]
export const DENSITIES = ['compact', 'standard', 'roomy'] as const
export type Density = (typeof DENSITIES)[number]
export const MOTIONS = ['full', 'reduced', 'off'] as const
export type Motion = (typeof MOTIONS)[number]
/** The groups a manager may lock (D8: density and motion are always the person's). */
export const LOCKABLE_GROUPS = ['colours', 'fonts', 'shape'] as const
export type LockableGroup = (typeof LOCKABLE_GROUPS)[number]

/** Five `#rrggbb` colours, lower case. */
export type StudioToneColours = Readonly<Record<StudioColourField, string>>

/** Studio token name → value, exactly as lookToStudioTokens writes it (`H S% L%`, or a pre-wrapped alias). */
export type StudioTokenMap = Readonly<Record<string, string>>

export interface StudioColours {
  readonly light: StudioToneColours
  readonly dark: StudioToneColours
  /** The tokens derived from the ten colours, per tone. */
  readonly tokens: Readonly<Record<StudioTone, StudioTokenMap>>
}

export interface StudioFonts {
  /** Font ids from the bundled list (`studio_fonts.json`); `code` must be a `mono` font. */
  readonly body: string
  readonly heading: string
  readonly code: string
  readonly headingWeight: HeadingWeight
  readonly headingCase: HeadingCase
}

export interface StudioShape {
  /** Whole px, RADIUS_MIN to RADIUS_MAX. */
  readonly radius: number
  readonly borderWidth: BorderWidth
  readonly shadow: Shadow
}

/** A full look: what a preset, the workspace look, a saved look and the resolved look are. */
export interface StudioLook {
  readonly schema: typeof STUDIO_LOOK_SCHEMA
  /** The preset it started from. */
  readonly preset: string
  /**
   * null = Studio's own colours: nothing is painted and globals.css stays exactly as it is (the *Studio*
   * preset). Editing a colour from there starts from STUDIO_OWN_COLOURS (lib/studio-look/tokens.ts).
   */
  readonly colours: StudioColours | null
  readonly fonts: StudioFonts
  readonly shape: StudioShape
  readonly density: Density
  readonly motion: Motion
}

/**
 * A person's changes (D14): any subset. `colours` is whole when present (a person who changes a
 * colour owns all ten, with their tokens); `fonts` and `shape` are field by field.
 */
export interface StudioLookFields {
  readonly colours?: StudioColours | null
  readonly fonts?: Partial<StudioFonts>
  readonly shape?: Partial<StudioShape>
  readonly density?: Density
  readonly motion?: Motion
}

export type StudioLocks = Readonly<Record<LockableGroup, boolean>>

export interface SavedStudioLook {
  /** 1 to 64 of A-Z a-z 0-9 _ - */
  readonly id: string
  /** 1 to 40 characters of plain text. */
  readonly name: string
  readonly look: StudioLook
}

export interface StudioPreset {
  readonly id: string
  readonly name: string
  /** One line on its character. */
  readonly sub: string
  /** Its tokens are derived by the browser when it is used (the file holds the colours only); null for *Studio*. */
  readonly look: Omit<StudioLook, 'colours'> & { readonly colours: Omit<StudioColours, 'tokens'> | null }
}

export interface StudioFont {
  readonly id: string
  readonly name: string
  readonly role: 'text' | 'mono'
  /** The CSS family the web paints with, a `--look-font-*` value. */
  readonly family: string
  readonly weights: readonly HeadingWeight[]
  readonly licence: 'OFL-1.1'
}

/** Where each resolved group came from. */
export type StudioLookSource = 'studio' | 'workspace' | 'mine'

/** GET /api/themes/studio-look/resolved (also the phone's answer). */
export interface ResolvedStudioLook {
  readonly schema: typeof STUDIO_LOOK_SCHEMA
  /** null when nobody set anything: plain Studio, nothing to paint. */
  readonly look: StudioLook | null
  /** Per group, which layer it came from. */
  readonly sources: Readonly<Record<'colours' | 'fonts' | 'shape' | 'density' | 'motion', StudioLookSource>>
  /** null when the resolved colours are Studio's own (globals.css paints them; the phone paints its own Studio). */
  readonly tokens: Readonly<Record<StudioTone, StudioTokenMap>> | null
}

/** GET /api/themes/studio-look, and the answer of both PUTs. */
export interface StudioLookState {
  readonly workspace: { readonly look: StudioLook | null; readonly locks: StudioLocks }
  readonly mine: { readonly fields: StudioLookFields; readonly saved: readonly SavedStudioLook[] }
  readonly presets: readonly StudioPreset[]
  readonly fonts: readonly StudioFont[]
  readonly resolved: ResolvedStudioLook
  /** Whether the caller may change the workspace look (workspace:manage). */
  readonly mayManage: boolean
}

/** PUT /api/themes/studio-look/mine: both keys, every time (a save replaces both). */
export interface PutMyStudioLook {
  readonly fields: StudioLookFields
  readonly saved: readonly SavedStudioLook[]
}

/** PUT /api/themes/studio-look/workspace: both keys; `look: null` puts the workspace back on plain Studio. */
export interface PutWorkspaceStudioLook {
  readonly look: StudioLook | null
  readonly locks: StudioLocks
}

/** A 422's body: `{detail, errors}`, each error naming the field (`colours.light.text`) and, for contrast, the pair. */
export interface StudioLookError {
  readonly code: string
  readonly path: string
  readonly message: string
  /** The two colours measured (`#rrggbb`), the tokens they paint (server errors name them), the ratio and what it needed. */
  readonly pair?: {
    readonly foreground: string
    readonly background: string
    readonly tokens?: readonly [string, string]
    readonly ratio: number
    readonly needed: number
  }
}

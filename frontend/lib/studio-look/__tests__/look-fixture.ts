/**
 * PRD-301 — what the look editor's tests share: a font list, two presets (*Studio*, whose colours are Studio's
 * own, and *Plain*, with colours), Studio's own colours as the tokens module stands them in, and a
 * GET /api/themes/studio-look answer built from them.
 *
 * The tokens and check modules are another story's; each test file stands them in with vi.mock, using the
 * stand-ins below, so these tests hold the editor's own rules and not the derivation's.
 */
import type {
  SavedStudioLook,
  StudioFont,
  StudioLocks,
  StudioLook,
  StudioLookFields,
  StudioLookState,
  StudioPreset,
  StudioTone,
  StudioToneColours,
} from '../contract'
import { STUDIO_LOOK_SCHEMA } from '../contract'

export const FONTS: readonly StudioFont[] = [
  { id: 'geist', name: 'Geist', role: 'text', family: 'Geist', weights: [400, 500, 600, 700], licence: 'OFL-1.1' },
  { id: 'newsreader', name: 'Newsreader', role: 'text', family: 'Newsreader', weights: [400, 500], licence: 'OFL-1.1' },
  { id: 'instrument-serif', name: 'Instrument Serif', role: 'text', family: 'Instrument Serif', weights: [400], licence: 'OFL-1.1' },
  { id: 'geist-mono', name: 'Geist Mono', role: 'mono', family: 'Geist Mono', weights: [400, 500], licence: 'OFL-1.1' },
]

/** Studio's own colours, as the stand-in of lib/studio-look/tokens.ts gives them. */
export const OWN_COLOURS: Readonly<Record<StudioTone, StudioToneColours>> = {
  light: { accent: '#c2410c', background: '#f5f1e8', surface: '#fbf8f1', text: '#1c1917', border: '#d6d0c4' },
  dark: { accent: '#fb923c', background: '#14110f', surface: '#1c1917', text: '#f5f1e8', border: '#3a332d' },
}

const PLAIN_LIGHT: StudioToneColours = { accent: '#2563eb', background: '#ffffff', surface: '#f7f7f8', text: '#111111', border: '#d4d4d8' }
const PLAIN_DARK: StudioToneColours = { accent: '#60a5fa', background: '#0b0b0c', surface: '#161618', text: '#f4f4f5', border: '#3f3f46' }

/** The stand-in derivation: one token per tone, enough to see the tokens follow the colours. */
export function fakeTokens(light: StudioToneColours, dark: StudioToneColours) {
  return { light: { '--background': light.background }, dark: { '--background': dark.background } }
}

export const STUDIO_PRESET: StudioPreset = {
  id: 'studio',
  name: 'Studio',
  sub: 'Today’s Studio.',
  look: {
    schema: STUDIO_LOOK_SCHEMA,
    preset: 'studio',
    colours: null,
    fonts: { body: 'geist', heading: 'newsreader', code: 'geist-mono', headingWeight: 500, headingCase: 'as-written' },
    shape: { radius: 8, borderWidth: 1, shadow: 'soft' },
    density: 'standard',
    motion: 'full',
  },
}

export const PLAIN_PRESET: StudioPreset = {
  id: 'plain',
  name: 'Plain',
  sub: 'White and near-black, one blue accent.',
  look: {
    schema: STUDIO_LOOK_SCHEMA,
    preset: 'plain',
    colours: { light: PLAIN_LIGHT, dark: PLAIN_DARK },
    fonts: { body: 'geist', heading: 'geist', code: 'geist-mono', headingWeight: 600, headingCase: 'as-written' },
    shape: { radius: 6, borderWidth: 1, shadow: 'none' },
    density: 'standard',
    motion: 'full',
  },
}

export const PRESETS: readonly StudioPreset[] = [STUDIO_PRESET, PLAIN_PRESET]

/** *Plain* as a full look, its tokens as the stand-in derives them. */
export const PLAIN_LOOK: StudioLook = {
  ...PLAIN_PRESET.look,
  colours: { light: PLAIN_LIGHT, dark: PLAIN_DARK, tokens: fakeTokens(PLAIN_LIGHT, PLAIN_DARK) },
}

/** *Studio* as a full look. */
export const STUDIO_LOOK: StudioLook = { ...STUDIO_PRESET.look, colours: null }

export const NO_LOCKS: StudioLocks = { colours: false, fonts: false, shape: false }

export interface StateOptions {
  readonly workspaceLook?: StudioLook | null
  readonly locks?: Partial<StudioLocks>
  readonly fields?: StudioLookFields
  readonly mayManage?: boolean
  readonly saved?: readonly SavedStudioLook[]
}

/** GET /api/themes/studio-look as the server answers it. */
export function lookState(options: StateOptions = {}): StudioLookState {
  const workspaceLook = options.workspaceLook ?? null
  return {
    workspace: { look: workspaceLook, locks: { ...NO_LOCKS, ...options.locks } },
    mine: { fields: options.fields ?? {}, saved: options.saved ?? [] },
    presets: PRESETS,
    fonts: FONTS,
    resolved: {
      schema: STUDIO_LOOK_SCHEMA,
      look: workspaceLook,
      sources: { colours: 'studio', fonts: 'studio', shape: 'studio', density: 'studio', motion: 'studio' },
      tokens: null,
    },
    mayManage: options.mayManage ?? false,
  }
}

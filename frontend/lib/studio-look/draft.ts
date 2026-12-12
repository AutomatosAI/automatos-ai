/**
 * PRD-301 §4.3, §4.7 (US-302, US-304) — the look editor's draft, as pure functions: where a draft starts, every
 * change a control makes, whether it is *Edited*, what a save sends, and the two resets.
 *
 * - **You › Look** (`mine`) edits the look the person sees: the workspace look (else the *Studio* preset) with
 *   their fields on top. A locked group stays the workspace's. Save sends only what differs (D14).
 * - **Workspace › Workspace look** (`workspace`) edits the workspace look and its locks. Save sends the full look,
 *   or `null` when it is plain *Studio* again, so a workspace back on Studio paints nothing.
 *
 * Every update returns a new draft; nothing is changed in place.
 */
import { checkStudioColours } from './check'
import { LOCKABLE_GROUPS } from './contract'
import { coloursWithTokens, withColour, withOtherToneFrom } from './draft-colours'
import { personalFields, sameLook, withFields } from './draft-compare'
import type {
  Density,
  HeadingWeight,
  LockableGroup,
  Motion,
  PutMyStudioLook,
  PutWorkspaceStudioLook,
  StudioColourField,
  StudioFont,
  StudioFonts,
  StudioLocks,
  StudioLook,
  StudioLookError,
  StudioLookState,
  StudioPreset,
  StudioShape,
  StudioTone,
} from './contract'

/** The preset a workspace with no look is on: today's Studio (§4.2). */
export const STUDIO_PRESET_ID = 'studio'

export type LookLayer = 'mine' | 'workspace'

export interface LookDraft {
  readonly layer: LookLayer
  /** The full look being edited: what the preview paints and the check measures. */
  readonly look: StudioLook
  /** The workspace's locks: changed in Workspace look, read in You › Look. */
  readonly locks: StudioLocks
}

export function findPreset(presets: readonly StudioPreset[], id: string): StudioPreset | undefined {
  return presets.find((preset) => preset.id === id)
}

/** A preset as a full look, its tokens derived in the browser (the file holds the colours only). */
export function presetLook(preset: StudioPreset): StudioLook {
  const { colours } = preset.look
  return { ...preset.look, colours: colours === null ? null : coloursWithTokens(colours.light, colours.dark) }
}

/** The look under a person's: the workspace's, else the *Studio* preset; null only when the server sent neither. */
export function workspaceBase(state: StudioLookState): StudioLook | null {
  if (state.workspace.look !== null) return state.workspace.look
  const preset = findPreset(state.presets, STUDIO_PRESET_ID) ?? state.presets[0]
  return preset === undefined ? null : presetLook(preset)
}

/** Where a layer's draft starts: the person's look as they see it, or the workspace look. */
export function startDraft(layer: LookLayer, state: StudioLookState, base: StudioLook): LookDraft {
  const { locks } = state.workspace
  const look = layer === 'mine' ? withFields(base, state.mine.fields, locks) : base
  return { layer, look, locks }
}

function withLook(draft: LookDraft, change: Partial<StudioLook>): LookDraft {
  return { ...draft, look: { ...draft.look, ...change } }
}

/** In You › Look a locked group keeps what it shows (the workspace's); every other group takes `next`. */
function keepLocked(draft: LookDraft, next: StudioLook): StudioLook {
  if (draft.layer === 'workspace') return next
  const { locks, look } = draft
  return {
    ...next,
    colours: locks.colours ? look.colours : next.colours,
    fonts: locks.fonts ? look.fonts : next.fonts,
    shape: locks.shape ? look.shape : next.shape,
  }
}

/** A preset picked: it replaces the draft (but not a locked group, in You › Look). */
export function applyPreset(draft: LookDraft, preset: StudioPreset): LookDraft {
  return { ...draft, look: keepLocked(draft, presetLook(preset)) }
}

/**
 * A saved look applied in You › Look: it replaces the draft in every group the workspace has not locked, and the
 * save then stores it as the person's fields, diffed against the workspace look like any edit.
 */
export function applyLook(draft: LookDraft, look: StudioLook): LookDraft {
  return { ...draft, look: keepLocked(draft, look) }
}

/** The groups the workspace locked, which a preset or a saved look leaves as they are in You › Look. */
export function lockedGroups(draft: LookDraft): readonly LockableGroup[] {
  return draft.layer === 'mine' ? LOCKABLE_GROUPS.filter((group) => draft.locks[group]) : []
}

/** The *Workspace look* card, and Reset, in You › Look: no fields of the person's, so the look under theirs. */
export function resetMine(draft: LookDraft, base: StudioLook): LookDraft {
  return { ...draft, look: keepLocked(draft, base) }
}

/** Reset to preset, in Workspace look: the preset the look started from, with no change. */
export function resetToPreset(draft: LookDraft, presets: readonly StudioPreset[]): LookDraft {
  const preset = findPreset(presets, draft.look.preset)
  return preset === undefined ? draft : { ...draft, look: presetLook(preset) }
}

export function setColour(draft: LookDraft, tone: StudioTone, field: StudioColourField, value: string): LookDraft {
  return withLook(draft, { colours: withColour(draft.look.colours, tone, field, value) })
}

/** *Make the other tone from this one*: `from` kept, the other tone made by OTHER_TONE_RULE. */
export function makeOtherTone(draft: LookDraft, from: StudioTone): LookDraft {
  return withLook(draft, { colours: withOtherToneFrom(draft.look.colours, from) })
}

export function setFonts(draft: LookDraft, change: Partial<StudioFonts>): LookDraft {
  return withLook(draft, { fonts: { ...draft.look.fonts, ...change } })
}

export function setShape(draft: LookDraft, change: Partial<StudioShape>): LookDraft {
  return withLook(draft, { shape: { ...draft.look.shape, ...change } })
}

export function setDensity(draft: LookDraft, density: Density): LookDraft {
  return withLook(draft, { density })
}

export function setMotion(draft: LookDraft, motion: Motion): LookDraft {
  return withLook(draft, { motion })
}

export function setLock(draft: LookDraft, group: LockableGroup, locked: boolean): LookDraft {
  return { ...draft, locks: { ...draft.locks, [group]: locked } }
}

/** The shipped weight nearest `wanted` (the lighter of two as near); `wanted` when the font ships it. */
export function nearestWeight(weights: readonly HeadingWeight[], wanted: HeadingWeight): HeadingWeight {
  if (weights.length === 0 || weights.includes(wanted)) return wanted
  return weights.reduce((best, weight) => {
    const closer = Math.abs(weight - wanted) < Math.abs(best - wanted)
    const asNearButLighter = Math.abs(weight - wanted) === Math.abs(best - wanted) && weight < best
    return closer || asNearButLighter ? weight : best
  })
}

export interface HeadingPick {
  readonly draft: LookDraft
  /** The weight the heading moved to because the new font does not ship the one chosen; null when it stayed. */
  readonly movedTo: HeadingWeight | null
}

/** A heading font picked: the weight moves to the nearest the font ships when it drops the chosen one (§4.6). */
export function pickHeadingFont(draft: LookDraft, fontId: string, fonts: readonly StudioFont[]): HeadingPick {
  const weights = fonts.find((font) => font.id === fontId)?.weights ?? []
  const wanted = draft.look.fonts.headingWeight
  const weight = nearestWeight(weights, wanted)
  return { draft: setFonts(draft, { heading: fontId, headingWeight: weight }), movedTo: weight === wanted ? null : weight }
}

/** The look differs from the preset it started from (an unknown preset: not marked). */
export function isEdited(look: StudioLook, presets: readonly StudioPreset[]): boolean {
  const preset = findPreset(presets, look.preset)
  return preset !== undefined && !sameLook(look, presetLook(preset))
}

/** The check's errors for the look's colours (§4.5); none while the colours are Studio's own (null). */
export function lookErrors(look: StudioLook): readonly StudioLookError[] {
  return look.colours === null ? [] : checkStudioColours(look.colours)
}

/** PUT /api/themes/studio-look/mine: the person's fields (D14) and their saved looks, unchanged. */
export function myLookBody(draft: LookDraft, base: StudioLook, state: StudioLookState): PutMyStudioLook {
  return { fields: personalFields(draft.look, base, state.mine.fields, state.workspace.locks), saved: state.mine.saved }
}

/** PUT /api/themes/studio-look/workspace: the look, or null when it is plain *Studio*; and the locks. */
export function workspaceLookBody(draft: LookDraft, presets: readonly StudioPreset[]): PutWorkspaceStudioLook {
  const plain = draft.look.preset === STUDIO_PRESET_ID && !isEdited(draft.look, presets)
  return { look: plain ? null : draft.look, locks: draft.locks }
}

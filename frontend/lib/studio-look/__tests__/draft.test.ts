/**
 * PRD-301 §4.3, §4.5, §4.7 (US-302, US-304) — the look editor's draft: where each layer starts, a preset picked
 * (and a locked group kept), a colour set from Studio's own with the tokens derived again, the other tone made by
 * the named rule, the heading weight moved to one the font ships, *Edited*, what each save sends (a person's
 * fields only where they differ, colours as one group, a locked group's fields kept), and the two resets. No
 * update changes the draft it was given.
 *
 * The derivation and the check are stood in (lib/studio-look/tokens.ts and check.ts are another story's).
 */
import { describe, expect, it, vi } from 'vitest'

vi.mock('@/lib/studio-look/tokens', async () => {
  const fixture = await import('./look-fixture')
  return { STUDIO_OWN_COLOURS: fixture.OWN_COLOURS, deriveStudioTokens: fixture.fakeTokens }
})
const checks = vi.hoisted(() => ({ errors: [] as unknown[], fix: '#0a0a0a' }))
vi.mock('@/lib/studio-look/check', () => ({
  checkStudioColours: vi.fn(() => checks.errors),
  readableFix: vi.fn(() => checks.fix),
}))

import { colourPlaceOf, errorsAt, fixOf, normaliseHex, otherToneOf } from '../draft-colours'
import {
  applyPreset,
  isEdited,
  lookErrors,
  makeOtherTone,
  myLookBody,
  nearestWeight,
  pickHeadingFont,
  resetMine,
  resetToPreset,
  setColour,
  setDensity,
  setFonts,
  setLock,
  setShape,
  startDraft,
  workspaceBase,
  workspaceLookBody,
} from '../draft'
import type { StudioLookError } from '../contract'
import { FONTS, OWN_COLOURS, PLAIN_LOOK, PLAIN_PRESET, PRESETS, STUDIO_LOOK, lookState } from './look-fixture'

function deepFrozen<T>(value: T): T {
  if (value !== null && typeof value === 'object') {
    Object.values(value as object).forEach(deepFrozen)
    Object.freeze(value)
  }
  return value
}

describe('where a draft starts', () => {
  it('a workspace with no look starts from the Studio preset, colours Studio’s own', () => {
    const state = lookState()
    const base = workspaceBase(state)
    expect(base).toEqual(STUDIO_LOOK)
    expect(startDraft('workspace', state, base!).look).toEqual(STUDIO_LOOK)
  })

  it('You › Look is the workspace look with the person’s fields on top', () => {
    const state = lookState({ workspaceLook: PLAIN_LOOK, fields: { shape: { radius: 12 }, density: 'roomy' } })
    const draft = startDraft('mine', state, workspaceBase(state)!)
    expect(draft.look.shape).toEqual({ ...PLAIN_LOOK.shape, radius: 12 })
    expect(draft.look.density).toBe('roomy')
    expect(draft.look.fonts).toEqual(PLAIN_LOOK.fonts)
  })

  it('a locked group stays the workspace’s, whatever the person’s fields hold', () => {
    const state = lookState({ workspaceLook: PLAIN_LOOK, locks: { shape: true }, fields: { shape: { radius: 20 } } })
    expect(startDraft('mine', state, workspaceBase(state)!).look.shape).toEqual(PLAIN_LOOK.shape)
  })
})

describe('changing the draft', () => {
  const state = lookState()
  const start = deepFrozen(startDraft('workspace', state, workspaceBase(state)!))

  it('a preset replaces the draft and is marked Based on it, not Edited', () => {
    const picked = applyPreset(start, PLAIN_PRESET)
    expect(picked.look).toEqual(PLAIN_LOOK)
    expect(picked.look.preset).toBe('plain')
    expect(isEdited(picked.look, PRESETS)).toBe(false)
  })

  it('in You › Look a preset leaves a locked group as the workspace set it', () => {
    const mineState = lookState({ locks: { colours: true } })
    const mine = startDraft('mine', mineState, workspaceBase(mineState)!)
    expect(applyPreset(mine, PLAIN_PRESET).look.colours).toBeNull()
    expect(applyPreset(mine, PLAIN_PRESET).look.fonts).toEqual(PLAIN_LOOK.fonts)
  })

  it('a colour set while the colours were Studio’s own starts from Studio’s own, and derives both tones', () => {
    const next = setColour(start, 'light', 'accent', '#AA0000')
    expect(next.look.colours?.light).toEqual({ ...OWN_COLOURS.light, accent: '#aa0000' })
    expect(next.look.colours?.dark).toEqual(OWN_COLOURS.dark)
    expect(next.look.colours?.tokens).toEqual({
      light: { '--background': OWN_COLOURS.light.background }, dark: { '--background': OWN_COLOURS.dark.background },
    })
    expect(isEdited(next.look, PRESETS)).toBe(true)
  })

  it('a background changed is in the tokens derived again', () => {
    const next = setColour(applyPreset(start, PLAIN_PRESET), 'dark', 'background', '#000000')
    expect(next.look.colours?.tokens.dark).toEqual({ '--background': '#000000' })
  })

  it('makes the other tone by swapping ground and ink', () => {
    const made = otherToneOf(OWN_COLOURS.light, 'dark')
    expect(made.background).toBe(OWN_COLOURS.light.text)
    expect(made.text).toBe(OWN_COLOURS.light.background)
    const next = makeOtherTone(start, 'light')
    expect(next.look.colours?.light).toEqual(OWN_COLOURS.light)
    expect(next.look.colours?.dark).toEqual(made)
  })

  it('fonts, shape, density and the locks change one field at a time', () => {
    expect(setFonts(start, { body: 'newsreader' }).look.fonts.body).toBe('newsreader')
    expect(setShape(start, { radius: 0 }).look.shape).toEqual({ ...STUDIO_LOOK.shape, radius: 0 })
    expect(setDensity(start, 'compact').look.density).toBe('compact')
    expect(setLock(start, 'fonts', true).locks).toEqual({ colours: false, fonts: true, shape: false })
  })

  it('a heading font that drops the chosen weight moves it to the nearest one shipped, and says so', () => {
    const heavy = setFonts(start, { heading: 'geist', headingWeight: 700 })
    const picked = pickHeadingFont(heavy, 'newsreader', FONTS)
    expect(picked.draft.look.fonts).toMatchObject({ heading: 'newsreader', headingWeight: 500 })
    expect(picked.movedTo).toBe(500)
    expect(pickHeadingFont(start, 'geist', FONTS).movedTo).toBeNull()
  })

  it('the nearest weight takes the lighter of two as near', () => {
    expect(nearestWeight([400, 600], 500)).toBe(400)
    expect(nearestWeight([400], 700)).toBe(400)
    expect(nearestWeight([400, 500], 500)).toBe(500)
  })
})

describe('what a save sends', () => {
  it('You › Look sends only what differs from the workspace look; colours as one group', () => {
    const state = lookState({ workspaceLook: PLAIN_LOOK })
    const base = workspaceBase(state)!
    const draft = setColour(setShape(startDraft('mine', state, base), { radius: 14 }), 'light', 'text', '#000000')
    const body = myLookBody(draft, base, state)
    expect(Object.keys(body.fields).sort()).toEqual(['colours', 'shape'])
    expect(body.fields.shape).toEqual({ radius: 14 })
    expect(body.fields.colours?.light).toEqual({ ...PLAIN_LOOK.colours!.light, text: '#000000' })
    expect(body.fields.colours?.dark).toEqual(PLAIN_LOOK.colours!.dark)
    expect(body.saved).toEqual([])
  })

  it('a person on the workspace look sends no fields', () => {
    const state = lookState({ workspaceLook: PLAIN_LOOK })
    const base = workspaceBase(state)!
    expect(myLookBody(startDraft('mine', state, base), base, state).fields).toEqual({})
  })

  it('a locked group’s fields are kept as they were, not dropped and not changed', () => {
    const state = lookState({ locks: { shape: true }, fields: { shape: { radius: 20 }, density: 'roomy' } })
    const base = workspaceBase(state)!
    const draft = setDensity(startDraft('mine', state, base), 'compact')
    expect(myLookBody(draft, base, state).fields).toEqual({ shape: { radius: 20 }, density: 'compact' })
  })

  it('Studio’s own colours over a workspace that set colours are sent as null', () => {
    const state = lookState({ workspaceLook: PLAIN_LOOK })
    const base = workspaceBase(state)!
    const draft = { ...startDraft('mine', state, base), look: { ...PLAIN_LOOK, colours: null } }
    expect(myLookBody(draft, base, state).fields).toEqual({ colours: null })
  })

  it('Workspace look sends the full look and the locks; plain Studio is sent as no look', () => {
    const state = lookState()
    const start = startDraft('workspace', state, workspaceBase(state)!)
    expect(workspaceLookBody(setLock(start, 'colours', true), PRESETS)).toEqual({
      look: null, locks: { colours: true, fonts: false, shape: false },
    })
    const plain = applyPreset(start, PLAIN_PRESET)
    expect(workspaceLookBody(plain, PRESETS).look).toEqual(PLAIN_LOOK)
    expect(workspaceLookBody(setShape(start, { radius: 2 }), PRESETS).look?.shape.radius).toBe(2)
  })
})

describe('the resets', () => {
  it('Reset in You › Look goes back to the workspace look', () => {
    const state = lookState({ workspaceLook: PLAIN_LOOK, fields: { density: 'roomy' } })
    const base = workspaceBase(state)!
    expect(resetMine(startDraft('mine', state, base), base).look).toEqual(PLAIN_LOOK)
  })

  it('Reset to preset goes back to the preset the look started from', () => {
    const state = lookState({ workspaceLook: { ...PLAIN_LOOK, shape: { ...PLAIN_LOOK.shape, radius: 22 } } })
    const draft = startDraft('workspace', state, workspaceBase(state)!)
    expect(isEdited(draft.look, PRESETS)).toBe(true)
    const reset = resetToPreset(draft, PRESETS)
    expect(reset.look).toEqual(PLAIN_LOOK)
    expect(isEdited(reset.look, PRESETS)).toBe(false)
  })
})

describe('the check and its fix', () => {
  const failing: StudioLookError = {
    code: 'contrast', path: 'colours.light.text', message: 'Text on background is hard to read.',
    pair: { foreground: '#999999', background: '#ffffff', ratio: 2.8, needed: 4.5 },
  }

  it('Studio’s own colours are never measured; set colours are', () => {
    checks.errors = [failing]
    expect(lookErrors(STUDIO_LOOK)).toEqual([])
    expect(lookErrors(PLAIN_LOOK)).toEqual([failing])
    checks.errors = []
  })

  it('reads the colour a path names, with or without the group', () => {
    expect(colourPlaceOf('colours.dark.border')).toEqual({ tone: 'dark', field: 'border' })
    expect(colourPlaceOf('light.accent')).toEqual({ tone: 'light', field: 'accent' })
    expect(colourPlaceOf('fonts.heading')).toBeNull()
    expect(errorsAt([failing], 'light', 'text')).toEqual([failing])
    expect(errorsAt([failing], 'dark', 'text')).toEqual([])
  })

  it('Fix moves the named colour against the other side of its pair', () => {
    const colours = { ...PLAIN_LOOK.colours!, light: { ...PLAIN_LOOK.colours!.light, text: '#999999' } }
    expect(fixOf(failing, colours)).toEqual({ tone: 'light', field: 'text', value: checks.fix })
    expect(fixOf({ ...failing, pair: undefined }, colours)).toBeNull()
  })

  it('reads a typed hex in the forms people type it', () => {
    expect(normaliseHex('#ABC')).toBe('#aabbcc')
    expect(normaliseHex('12ab34')).toBe('#12ab34')
    expect(normaliseHex('#12ab3')).toBeNull()
    expect(normaliseHex('red')).toBeNull()
  })
})

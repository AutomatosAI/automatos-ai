/**
 * PRD-315 1.6 — a missing key is said as "No key yet" inside Settings, and in the server's own sentence, which says
 * where to add one, everywhere else: the popup on an agent's page, the chat and the several-at-once form.
 */
import { describe, expect, it } from 'vitest'

import type { PickMode } from '../pick-mode'
import { READ_ONLY } from '../pick-mode'
import { NO_KEY_YET, NO_OWN_KEY_YET, reasonInSettings, reasonWords } from '../reason-words'
import { NO_KEY } from './model-fixtures'

const OWN_KEY_ONLY = { code: 'own_key_only', message: 'This provider runs on your own key only. Add one in Settings.' }
const QUARANTINED = { code: 'quarantined', message: 'This model is quarantined in this workspace.' }
const PICKING: PickMode = { kind: 'one', current: null, onPick: () => undefined }

describe('why a provider or a model cannot be used', () => {
  it('inside Settings is a state, not a way to Settings', () => {
    expect(reasonInSettings(NO_KEY, false)).toBe(NO_KEY_YET)
    expect(reasonInSettings(OWN_KEY_ONLY, false)).toBe(NO_OWN_KEY_YET)
    expect(reasonWords(NO_KEY, READ_ONLY, 'yes')).toBe(NO_KEY_YET)
  })

  it('stays the server’s sentence where a model is picked', () => {
    expect(reasonWords(NO_KEY, PICKING, 'yes')).toBe(NO_KEY.message)
    expect(reasonWords(OWN_KEY_ONLY, PICKING, 'no')).toBe(OWN_KEY_ONLY.message)
  })

  it('stays the server’s sentence where the install keeps keys to itself, and for any other reason', () => {
    expect(reasonWords(NO_KEY, READ_ONLY, 'install')).toBe(NO_KEY.message)
    expect(reasonWords(QUARANTINED, READ_ONLY, 'yes')).toBe(QUARANTINED.message)
  })
})

/**
 * PRD-293 US-404, US-207 — what Auto's Save sends and what a row shows: only the changed fields, each block's fields
 * inside its block; Auto's model as its provider and model together, the provider in the catalogue's spelling; a
 * new soul with the personality it belongs to; an edit put back to the value read is no edit; a row is "Changed"
 * only when a value is stored for it that differs from its default; a reset takes the model's pair back together.
 */
import { describe, expect, it, vi } from 'vitest'

vi.mock('@/lib/api-client', () => ({ apiClient: {} }))
vi.mock('@/lib/settings/auto-settings', () => ({
  isStored: (facts: { stored: readonly string[] }, path: string) => facts.stored.includes(path),
}))

import {
  NO_EDITS, editedCards, isChanged, payloadOf, resetGroup, resettableChanged, withEdit, withModel,
} from '../auto-values'
import { autoRead } from './auto-read-fixture'

const READ = autoRead({ personality_mode: 'custom', custom_soul: 'Old soul' })

describe('payloadOf', () => {
  it('sends nothing for an edit put back to the value read', () => {
    const edits = withEdit(READ, withEdit(READ, NO_EDITS, 'llm.temperature', 0.9), 'llm.temperature', 0.4)
    expect(edits).toEqual({})
    expect(payloadOf(READ, edits, 'supported')).toEqual({})
  })

  it('sends a new soul with the personality it belongs to', () => {
    const edits = withEdit(READ, NO_EDITS, 'custom_soul', 'New soul')
    expect(payloadOf(READ, edits, 'supported')).toEqual({ custom_soul: 'New soul', personality_mode: 'custom' })
  })

  it("sends Auto's model as its pair, the provider in the catalogue's spelling, beside the other model fields", () => {
    const edits = withEdit(READ, withModel(READ, NO_EDITS, 'OpenRouter', 'anthropic/claude-opus-5-5'), 'llm.max_tokens', 8000)
    expect(payloadOf(READ, edits, 'unknown')).toEqual({
      llm: { provider: 'openrouter', model_id: 'anthropic/claude-opus-5-5', max_tokens: 8000 },
    })
    expect(editedCards(edits)).toEqual(['model'])
  })

  it('names each card that holds an edit, in the form order', () => {
    const edits = withEdit(READ, withEdit(READ, NO_EDITS, 'harness.mode', 'propose'), 'proactive_level', 'silent')
    expect(editedCards(edits)).toEqual(['personality', 'review'])
  })
})

describe('Changed and Reset', () => {
  it('marks a row changed only when a value is stored for it that differs from its default', () => {
    expect(isChanged(READ, 'llm.temperature')).toBe(true)
    expect(isChanged(READ, 'communication_style')).toBe(false)
    expect(isChanged(READ, 'llm.max_tokens')).toBe(false)
  })

  it('lists the changed rows a reset can take back, and resets the model as a pair', () => {
    expect(resettableChanged(READ)).toEqual(['llm.temperature', 'heartbeat.enabled'])
    expect(resetGroup('llm.model_id')).toEqual(['llm.provider', 'llm.model_id'])
    expect(resetGroup('heartbeat.timezone')).toEqual(['heartbeat.timezone'])
  })
})

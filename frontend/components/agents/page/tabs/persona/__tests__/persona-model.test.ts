/**
 * PRD-291 §4.3, §4.5 — the Persona tab's pure rules: what the agent's read means, the Configure popup's exact
 * payload for each mode, when a draft differs from what was saved, and when Save refuses.
 */
import { describe, expect, it } from 'vitest'

import { CUSTOM_NEEDS_PROMPT, PREDEFINED_NEEDS_CHOICE } from '../persona-copy'
import {
  NO_PERSONA, agentPersonaOf, filterPersonas, personaCategories, personaListOf, personaPayload, personaPromptOf,
  personaRefusal, samePersona, startsFromPersona, withMode, withStartPrompt,
} from '../persona-model'
import type { PersonaChoice } from '../persona-model'

const predefined = (personaId: string | null): PersonaChoice => ({ mode: 'predefined', personaId, customPrompt: '' })
const custom = (customPrompt: string, personaId: string | null = null): PersonaChoice => ({ mode: 'custom', personaId, customPrompt })

describe('agentPersonaOf', () => {
  it('reads a custom prompt in use first, as the popup did', () => {
    const read = agentPersonaOf({ use_custom_persona: true, custom_persona_prompt: 'Be brief.', persona_id: 'p1' })
    expect(read.choice).toEqual(custom('Be brief.'))
  })

  it('reads an assigned persona with its name and prompt', () => {
    const read = agentPersonaOf({ persona_id: 'p1', persona_name: 'Clerk', system_prompt: 'Check twice.', use_custom_persona: false })
    expect(read).toEqual({ choice: predefined('p1'), personaName: 'Clerk', personaPrompt: 'Check twice.' })
  })

  it('reads anything else, a custom flag without text included, as no persona', () => {
    expect(agentPersonaOf({ use_custom_persona: true, custom_persona_prompt: '' }).choice).toEqual(NO_PERSONA)
    expect(agentPersonaOf(null).choice).toEqual(NO_PERSONA)
  })
})

describe('personaPayload', () => {
  it('sends a chosen persona alone', () => {
    expect(personaPayload(predefined('p1'))).toEqual({ use_custom: false, persona_id: 'p1' })
  })

  it('sends a custom prompt with use_custom', () => {
    expect(personaPayload(custom('Be brief.', 'p1'))).toEqual({ use_custom: true, custom_prompt: 'Be brief.' })
  })

  it('clears both for no persona, and for a mode left without its value', () => {
    const cleared = { use_custom: false, persona_id: null, custom_prompt: null }
    expect(personaPayload(NO_PERSONA)).toEqual(cleared)
    expect(personaPayload(predefined(null))).toEqual(cleared)
    expect(personaPayload(custom(''))).toEqual(cleared)
  })
})

describe('samePersona', () => {
  it('is the same when Save would send the same thing', () => {
    expect(samePersona(NO_PERSONA, predefined(null))).toBe(true)
    expect(samePersona(custom('a', 'p1'), custom('a'))).toBe(true)
  })

  it('differs on another persona, another prompt or another mode', () => {
    expect(samePersona(predefined('p1'), predefined('p2'))).toBe(false)
    expect(samePersona(custom('a'), custom('b'))).toBe(false)
    expect(samePersona(predefined('p1'), custom('a', 'p1'))).toBe(false)
  })
})

describe('personaRefusal', () => {
  it('refuses a blank custom prompt and a predefined mode with no persona', () => {
    expect(personaRefusal(custom('   '))).toBe(CUSTOM_NEEDS_PROMPT)
    expect(personaRefusal(predefined(null))).toBe(PREDEFINED_NEEDS_CHOICE)
  })

  it('lets every other choice through', () => {
    expect(personaRefusal(NO_PERSONA)).toBeNull()
    expect(personaRefusal(predefined('p1'))).toBeNull()
    expect(personaRefusal(custom('Be brief.'))).toBeNull()
  })
})

describe('mode changes', () => {
  it('clears both values on No persona and keeps the persona under Custom', () => {
    expect(withMode(custom('a', 'p1'), 'none')).toEqual(NO_PERSONA)
    expect(withMode(predefined('p1'), 'custom')).toEqual(custom('', 'p1'))
  })

  it('starts Custom from the chosen persona only while the custom text is empty', () => {
    expect(startsFromPersona(predefined('p1'), 'custom')).toBe(true)
    expect(startsFromPersona({ ...predefined('p1'), customPrompt: 'mine' }, 'custom')).toBe(false)
    expect(startsFromPersona(predefined(null), 'custom')).toBe(false)
    expect(startsFromPersona(predefined('p1'), 'predefined')).toBe(false)
  })

  it('fills the prompt that arrives late unless the person moved on', () => {
    expect(withStartPrompt(custom('', 'p1'), 'p1', 'Check twice.')).toEqual(custom('Check twice.', 'p1'))
    expect(withStartPrompt(custom('typed', 'p1'), 'p1', 'Check twice.')).toEqual(custom('typed', 'p1'))
    expect(withStartPrompt(predefined('p1'), 'p1', 'Check twice.')).toEqual(predefined('p1'))
    expect(withStartPrompt(custom('', 'p2'), 'p1', 'Check twice.')).toEqual(custom('', 'p2'))
  })
})

describe('the personas list', () => {
  const read = {
    items: [
      { id: 'p1', name: 'Clerk', category: 'Finance', voice_description: 'Checks twice.', suggested_temperature: 0.3 },
      { id: 'p2', name: 'Auditor', category: 'Finance', description: 'Finds gaps.' },
      { id: 'p3', name: 'Writer', category: null },
      { name: 'no id' },
    ],
  }

  it('keeps rows with an id and a name, with the voice line before the description', () => {
    const list = personaListOf(read)
    expect(list.map((item) => item.id)).toEqual(['p1', 'p2', 'p3'])
    expect(list[0]).toEqual({ id: 'p1', name: 'Clerk', category: 'Finance', line: 'Checks twice.', suggestedTemperature: 0.3 })
    expect(list[1].line).toBe('Finds gaps.')
    expect(personaListOf([{ id: 'x', name: 'Bare list' }])).toHaveLength(1)
  })

  it('lists each category once and filters by one', () => {
    const list = personaListOf(read)
    expect(personaCategories(list)).toEqual(['Finance'])
    expect(filterPersonas(list, 'Finance').map((item) => item.id)).toEqual(['p1', 'p2'])
    expect(filterPersonas(list, null)).toHaveLength(3)
  })

  it("reads a persona's own system prompt", () => {
    expect(personaPromptOf({ system_prompt: 'Check twice.' })).toBe('Check twice.')
    expect(personaPromptOf({ system_prompt: null })).toBeNull()
  })
})

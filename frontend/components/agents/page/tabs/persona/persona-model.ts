/**
 * PRD-291 §4.3 — the Persona tab's choice as pure data: what the agent's persona read means, what the
 * page's Save sends (`PUT /api/agents/{id}/persona`, the Configure popup's exact payload), whether a draft
 * differs from what was saved, and when a draft cannot be saved at all.
 */
import { CUSTOM_NEEDS_PROMPT, PREDEFINED_NEEDS_CHOICE } from './persona-copy'

export type PersonaMode = 'none' | 'predefined' | 'custom'

export const PERSONA_MODES: readonly PersonaMode[] = ['none', 'predefined', 'custom']

/** The person's choice on the tab. `personaId` is kept under Custom so the prompt can say where it started. */
export interface PersonaChoice {
  readonly mode: PersonaMode
  readonly personaId: string | null
  readonly customPrompt: string
}

/** One row of `GET /api/personas` (its summary carries no system prompt). */
export interface PersonaSummary {
  readonly id: string
  readonly name: string
  readonly category: string | null
  readonly line: string | null
  readonly suggestedTemperature: number | null
}

/** `GET /api/agents/{id}/persona`, as the tab uses it. */
export interface AgentPersonaRead {
  readonly choice: PersonaChoice
  /** The assigned predefined persona's name and prompt, when there is one. */
  readonly personaName: string | null
  readonly personaPrompt: string | null
}

export interface PersonaPayload {
  readonly use_custom: boolean
  readonly persona_id?: string | null
  readonly custom_prompt?: string | null
}

export const NO_PERSONA: PersonaChoice = { mode: 'none', personaId: null, customPrompt: '' }

type JsonRecord = Readonly<Record<string, unknown>>

function isRecord(value: unknown): value is JsonRecord {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function text(value: unknown): string | null {
  return typeof value === 'string' && value ? value : null
}

/** The agent's persona read, with the popup's order: a custom prompt in use, then a persona, then none. */
export function agentPersonaOf(read: unknown): AgentPersonaRead {
  const data = isRecord(read) ? read : {}
  const custom = text(data.custom_persona_prompt)
  const personaId = text(data.persona_id)
  if (data.use_custom_persona === true && custom) {
    return { choice: { mode: 'custom', personaId: null, customPrompt: custom }, personaName: null, personaPrompt: null }
  }
  if (personaId) {
    return {
      choice: { mode: 'predefined', personaId, customPrompt: '' },
      personaName: text(data.persona_name) ?? text(data.name),
      personaPrompt: text(data.system_prompt),
    }
  }
  return { choice: NO_PERSONA, personaName: null, personaPrompt: null }
}

function personaSummaryOf(item: unknown): PersonaSummary | null {
  if (!isRecord(item)) return null
  const id = text(item.id)
  const name = text(item.name)
  if (!id || !name) return null
  const temperature = item.suggested_temperature
  return {
    id,
    name,
    category: text(item.category),
    line: text(item.voice_description) ?? text(item.description),
    suggestedTemperature: typeof temperature === 'number' ? temperature : null,
  }
}

/** `GET /api/personas` answers `{ items }`; the popup also accepted a bare list and older keys. */
export function personaListOf(read: unknown): PersonaSummary[] {
  const data = isRecord(read) ? (read.items ?? read.personas ?? read.data) : read
  if (!Array.isArray(data)) return []
  return data.map(personaSummaryOf).filter((item): item is PersonaSummary => item !== null)
}

/** `GET /api/personas/{id}`'s system prompt, or null. */
export function personaPromptOf(read: unknown): string | null {
  return isRecord(read) ? text(read.system_prompt) : null
}

/** The categories the list holds, once each, in the list's order. */
export function personaCategories(list: readonly PersonaSummary[]): string[] {
  return [...new Set(list.map((item) => item.category).filter((item): item is string => item !== null))]
}

/** The rows under a category filter; null is every category. */
export function filterPersonas(list: readonly PersonaSummary[], category: string | null): PersonaSummary[] {
  return category === null ? [...list] : list.filter((item) => item.category === category)
}

/**
 * The popup's payload rules, unchanged: a chosen persona; a custom prompt (only when it has text); anything
 * else clears both.
 */
export function personaPayload(choice: PersonaChoice): PersonaPayload {
  if (choice.mode === 'predefined' && choice.personaId) {
    return { use_custom: false, persona_id: choice.personaId }
  }
  if (choice.mode === 'custom' && choice.customPrompt) {
    return { use_custom: true, custom_prompt: choice.customPrompt }
  }
  return { use_custom: false, persona_id: null, custom_prompt: null }
}

/** Two choices are the same when Save would send the same thing for both. */
export function samePersona(a: PersonaChoice, b: PersonaChoice): boolean {
  const left = personaPayload(a)
  const right = personaPayload(b)
  return left.use_custom === right.use_custom
    && (left.persona_id ?? null) === (right.persona_id ?? null)
    && (left.custom_prompt ?? null) === (right.custom_prompt ?? null)
}

/** Why this choice cannot be saved, in a sentence for the person; null when it can. */
export function personaRefusal(choice: PersonaChoice): string | null {
  if (choice.mode === 'custom' && !choice.customPrompt.trim()) return CUSTOM_NEEDS_PROMPT
  if (choice.mode === 'predefined' && !choice.personaId) return PREDEFINED_NEEDS_CHOICE
  return null
}

/** The choice after the person picks a mode. No persona clears both fields, as the popup did. */
export function withMode(choice: PersonaChoice, mode: PersonaMode): PersonaChoice {
  return mode === 'none' ? NO_PERSONA : { ...choice, mode }
}

/** Whether picking `mode` should start the custom text from the chosen persona's prompt (the popup's pre-fill). */
export function startsFromPersona(choice: PersonaChoice, mode: PersonaMode): choice is PersonaChoice & { personaId: string } {
  return mode === 'custom' && !choice.customPrompt && choice.personaId !== null
}

/**
 * Custom after a predefined persona starts from that persona's prompt: filled in when the prompt arrives,
 * unless the person has left Custom, picked another persona or typed meanwhile.
 */
export function withStartPrompt(choice: PersonaChoice, personaId: string, prompt: string): PersonaChoice {
  if (choice.mode !== 'custom' || choice.customPrompt || choice.personaId !== personaId) return choice
  return { ...choice, customPrompt: prompt }
}

'use client'

/**
 * PRD-290 §4.3 — the Persona tab's reads, as the Configure popup made them: the agent's persona
 * (`GET /api/agents/{id}/persona`) and the personas to choose from (`GET /api/personas`). Only the agent's
 * read decides whether the tab can edit: while it has not answered, or after it failed, the tab draws no
 * form and registers no part, so a default is never saved over a stored persona.
 *
 * The list's summaries carry no system prompt, so a persona's prompt is read on demand
 * (`GET /api/personas/{id}`) and kept for the life of the tab.
 */
import { useCallback, useEffect, useRef, useState } from 'react'

import { apiClient } from '@/lib/api-client'
import { agentPersonaOf, personaListOf, personaPromptOf } from './persona-model'
import type { AgentPersonaRead, PersonaSummary } from './persona-model'

export type PersonaLoad =
  | { readonly state: 'loading' }
  | { readonly state: 'failed' }
  | { readonly state: 'ready'; readonly read: AgentPersonaRead }

export type PersonaList =
  | { readonly state: 'loading' }
  | { readonly state: 'failed' }
  | { readonly state: 'ready'; readonly items: readonly PersonaSummary[] }

export interface PersonaReads {
  readonly load: PersonaLoad
  readonly list: PersonaList
  retry(): void
}

export function usePersonaReads(agentId: number): PersonaReads {
  const [load, setLoad] = useState<PersonaLoad>({ state: 'loading' })
  const [list, setList] = useState<PersonaList>({ state: 'loading' })
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    let live = true
    setLoad({ state: 'loading' })
    setList({ state: 'loading' })
    apiClient.get<unknown>(`/api/agents/${agentId}/persona`)
      .then((read) => { if (live) setLoad({ state: 'ready', read: agentPersonaOf(read) }) })
      .catch((error: unknown) => {
        console.error("The agent's persona did not load:", error)
        if (live) setLoad({ state: 'failed' })
      })
    apiClient.get<unknown>('/api/personas')
      .then((read) => { if (live) setList({ state: 'ready', items: personaListOf(read) }) })
      .catch((error: unknown) => {
        console.error('The personas did not load:', error)
        if (live) setList({ state: 'failed' })
      })
    return () => { live = false }
  }, [agentId, attempt])

  const retry = useCallback(() => setAttempt((count) => count + 1), [])
  return { load, list, retry }
}

/** A persona's prompt read (no entry until it is first asked for); a ready prompt is null when there is none. */
export type PromptEntry =
  | { readonly state: 'loading' }
  | { readonly state: 'failed' }
  | { readonly state: 'ready'; readonly prompt: string | null }

function seededPrompts(known: Readonly<Record<string, string>>): Readonly<Record<string, PromptEntry>> {
  return Object.fromEntries(Object.entries(known).map(([id, prompt]): [string, PromptEntry] => [id, { state: 'ready', prompt }]))
}

export interface PersonaPrompts {
  readonly prompts: Readonly<Record<string, PromptEntry>>
  /** Reads the prompt once; resolves to it, or null when there is none or the read failed. */
  fetchPrompt(personaId: string): Promise<string | null>
}

/** `known` seeds the cache with a prompt the agent's own read already gave (its assigned persona). */
export function usePersonaPrompts(known: Readonly<Record<string, string>>): PersonaPrompts {
  const [prompts, setPrompts] = useState<Readonly<Record<string, PromptEntry>>>(() => seededPrompts(known))
  const latest = useRef(prompts)
  latest.current = prompts

  const fetchPrompt = useCallback(async (personaId: string): Promise<string | null> => {
    const entry = latest.current[personaId]
    if (entry?.state === 'ready') return entry.prompt
    setPrompts((prev) => ({ ...prev, [personaId]: { state: 'loading' } }))
    try {
      const prompt = personaPromptOf(await apiClient.get<unknown>(`/api/personas/${encodeURIComponent(personaId)}`))
      setPrompts((prev) => ({ ...prev, [personaId]: { state: 'ready', prompt } }))
      return prompt
    } catch (error: unknown) {
      console.error('A persona prompt did not load:', error)
      setPrompts((prev) => ({ ...prev, [personaId]: { state: 'failed' } }))
      return null
    }
  }, [])

  return { prompts, fetchPrompt }
}

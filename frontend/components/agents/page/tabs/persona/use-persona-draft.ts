'use client'

/**
 * PRD-291 §4.5 — the Persona tab's unsaved choice, saved by the page's one Save as the part "Persona".
 *
 * Only mounted once the agent's persona has loaded (see `usePersonaReads`), so the part never saves a
 * default over a stored persona. A failed save rejects, and the page names the part; the popup only logged.
 */
import { useCallback, useState } from 'react'

import { apiClient } from '@/lib/api-client'
import { DraftRefusal } from '@/components/shared/page/draft/draft-model'
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import { PERSONA_PART_LABEL } from './persona-copy'
import { personaPayload, personaRefusal, samePersona, startsFromPersona, withMode, withStartPrompt } from './persona-model'
import type { PersonaChoice, PersonaMode } from './persona-model'

export const PERSONA_PART_ID = 'persona'

export interface PersonaDraftOptions {
  readonly agentId: number
  readonly initial: PersonaChoice
  /** Reads a persona's prompt (cached); null when there is none or it did not load. */
  fetchPrompt(personaId: string): Promise<string | null>
  /** Reads the agent again after a save. */
  refetch(): void
}

export interface PersonaDraft {
  readonly draft: PersonaChoice
  /** The predefined persona the agent has, as last loaded or saved; null when it has none. */
  readonly savedPersonaId: string | null
  readonly dirty: boolean
  chooseMode(mode: PersonaMode): void
  choosePersona(personaId: string): void
  setCustomPrompt(prompt: string): void
}

export function usePersonaDraft({ agentId, initial, fetchPrompt, refetch }: PersonaDraftOptions): PersonaDraft {
  const [saved, setSaved] = useState(initial)
  const [draft, setDraft] = useState(initial)
  const dirty = !samePersona(draft, saved)

  useDraftPart({
    id: PERSONA_PART_ID,
    area: 'persona',
    label: PERSONA_PART_LABEL,
    dirty,
    save: async () => {
      const refusal = personaRefusal(draft)
      if (refusal) throw new DraftRefusal(refusal)
      await apiClient.put(`/api/agents/${agentId}/persona`, personaPayload(draft))
      setSaved(draft)
      refetch()
    },
    discard: () => setDraft(saved),
  })

  const chooseMode = useCallback((mode: PersonaMode) => {
    setDraft((prev) => withMode(prev, mode))
    if (!startsFromPersona(draft, mode)) return
    const startId = draft.personaId
    void fetchPrompt(startId).then((prompt) => {
      if (prompt) setDraft((prev) => withStartPrompt(prev, startId, prompt))
    })
  }, [draft, fetchPrompt])

  const choosePersona = useCallback((personaId: string) => {
    setDraft((prev) => ({ ...prev, personaId }))
  }, [])

  const setCustomPrompt = useCallback((prompt: string) => {
    setDraft((prev) => ({ ...prev, customPrompt: prompt }))
  }, [])

  return { draft, savedPersonaId: saved.mode === 'predefined' ? saved.personaId : null, dirty, chooseMode, choosePersona, setCustomPrompt }
}

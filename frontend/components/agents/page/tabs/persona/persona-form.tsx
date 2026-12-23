'use client'

/**
 * PRD-291 §4.3, §4.5 — the Persona form for an editor. Drawn only once the agent's persona has loaded; it
 * registers the part "Persona", which the page's one Save saves (there is no Save of its own).
 *
 * PRD-307 — "Versions and tests" starts with a custom prompt typed here and not saved yet; while another choice waits
 * for Save (no persona, a ready one), it waits too.
 */
import { useMemo } from 'react'

import { PREDEFINED_NOTE } from '@/components/prompts/copy'
import { VersionsAndTests } from '@/components/prompts/versions-and-tests'
import { READABLE_CLASS } from '@/components/shared/page/columns'
import { PREDEFINED_TIP } from './persona-copy'
import { personaRefusal } from './persona-model'
import type { AgentPersonaRead, PersonaChoice } from './persona-model'
import { CustomPersonaField } from './custom-persona-field'
import { PersonaList } from './persona-list'
import { PersonaModePicker } from './persona-mode-picker'
import { usePersonaDraft } from './use-persona-draft'
import { usePersonaPrompts } from './use-persona-load'
import type { PersonaList as PersonaListRead } from './use-persona-load'

export interface PersonaFormProps {
  readonly agentId: number
  readonly read: AgentPersonaRead
  readonly list: PersonaListRead
  refetch(): void
  /** Other words of this persona went live in "Versions and tests". */
  onWordsLive(): void
}

function knownPrompts(read: AgentPersonaRead): Readonly<Record<string, string>> {
  const { personaId } = read.choice
  return personaId && read.personaPrompt ? { [personaId]: read.personaPrompt } : {}
}

function personaName(draft: PersonaChoice, read: AgentPersonaRead, list: PersonaListRead): string | null {
  if (!draft.personaId) return null
  const fromList = list.state === 'ready' ? list.items.find((item) => item.id === draft.personaId)?.name : undefined
  if (fromList) return fromList
  return draft.personaId === read.choice.personaId ? read.personaName : null
}

/** The custom prompt typed and not saved yet; null when nothing is unsaved, or what is unsaved is not words. */
function typedWords(draft: PersonaChoice, dirty: boolean): string | null {
  return dirty && draft.mode === 'custom' && draft.customPrompt.trim() ? draft.customPrompt : null
}

export function PersonaForm({ agentId, read, list, refetch, onWordsLive }: PersonaFormProps) {
  const known = useMemo(() => knownPrompts(read), [read])
  const prompts = usePersonaPrompts(known)
  const { draft, savedPersonaId, dirty, chooseMode, choosePersona, setCustomPrompt } = usePersonaDraft({
    agentId, initial: read.choice, fetchPrompt: prompts.fetchPrompt, refetch,
  })
  const refusal = dirty ? personaRefusal(draft) : null
  const typed = typedWords(draft, dirty)

  return (
    <div className="flex flex-col gap-6" data-testid="persona-form">
      <PersonaModePicker mode={draft.mode} onChange={chooseMode} />
      {draft.mode === 'predefined' && (
        <div className="flex flex-col gap-3">
          <PersonaList
            list={list} selectedId={draft.personaId} savedId={savedPersonaId} prompts={prompts} onSelect={choosePersona}
          />
          {refusal && <p role="alert" className="text-xs text-destructive">{refusal}</p>}
          {draft.personaId && <p className={`text-xs italic text-muted-foreground ${READABLE_CLASS}`}>{PREDEFINED_TIP}</p>}
        </div>
      )}
      {draft.mode === 'custom' && (
        <CustomPersonaField
          value={draft.customPrompt}
          startedFrom={personaName(draft, read, list)}
          refusal={refusal}
          onChange={setCustomPrompt}
        />
      )}
      <VersionsAndTests
        kind="agent_persona" target={String(agentId)} unsavedWords={typed} held={dirty && typed === null}
        note={read.choice.mode === 'predefined' ? PREDEFINED_NOTE : undefined} onChanged={onWordsLive}
      />
    </div>
  )
}

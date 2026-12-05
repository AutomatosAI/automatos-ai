'use client'

/** PRD-291 US-108 — the persona for a viewer: the choice and its prompt, as text. Nothing can be changed. */
import { READABLE_CLASS } from '@/components/shared/page/columns'
import { SECTION_HEADING } from '@/components/shared/page/page-parts'
import { PROMPT_WIDTH_CLASS } from './persona-layout'
import { MODE_LABELS, PERSONA_LEAD, PERSONA_TITLE, READ_NONE, READ_PROMPT_LABEL } from './persona-copy'
import type { AgentPersonaRead } from './persona-model'

const READ_BOX = 'min-h-[38px] rounded-lg border border-dashed border-border px-3 py-2 text-sm text-foreground'

function choiceLine(read: AgentPersonaRead): string {
  const { choice } = read
  if (choice.mode === 'predefined') return `${MODE_LABELS.predefined}: ${read.personaName ?? choice.personaId ?? ''}`
  return MODE_LABELS[choice.mode]
}

function promptOf(read: AgentPersonaRead): string | null {
  if (read.choice.mode === 'custom') return read.choice.customPrompt
  if (read.choice.mode === 'predefined') return read.personaPrompt
  return null
}

export function PersonaReadView({ read }: { read: AgentPersonaRead }) {
  const prompt = promptOf(read)
  return (
    <section aria-labelledby="agent-persona-read" className={`flex flex-col gap-4 ${PROMPT_WIDTH_CLASS}`}>
      <h2 id="agent-persona-read" className={SECTION_HEADING}>{PERSONA_TITLE}</h2>
      <p className={`text-xs text-muted-foreground ${READABLE_CLASS}`}>{PERSONA_LEAD}</p>
      <p className={READ_BOX} data-testid="persona-read-choice">
        {read.choice.mode === 'none' ? READ_NONE : choiceLine(read)}
      </p>
      {prompt && (
        <div className="flex flex-col gap-2">
          <span className="text-[13px] font-medium text-muted-foreground">{READ_PROMPT_LABEL}</span>
          <p className={`${READ_BOX} whitespace-pre-line`} data-testid="persona-read-prompt">{prompt}</p>
        </div>
      )}
    </section>
  )
}

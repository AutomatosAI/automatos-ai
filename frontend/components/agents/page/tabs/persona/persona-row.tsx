'use client'

/**
 * PRD-291 §4.3 — one predefined persona: chosen by its radio, opened to show its system prompt (read on
 * demand: the list's summaries carry none), marked "Selected" when it is the chosen one.
 */
import { Check } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import { HIDE_PROMPT, PROMPT_EMPTY, PROMPT_FAILED, PROMPT_LOADING, SELECTED, SHOW_PROMPT, temperatureLine } from './persona-copy'
import type { PersonaSummary } from './persona-model'
import type { PromptEntry } from './use-persona-load'

export interface PersonaRowProps {
  readonly persona: PersonaSummary
  readonly selected: boolean
  readonly open: boolean
  readonly prompt: PromptEntry | undefined
  onSelect(): void
  onToggleOpen(): void
}

function promptText(entry: PromptEntry | undefined): string {
  if (!entry || entry.state === 'loading') return PROMPT_LOADING
  if (entry.state === 'failed') return PROMPT_FAILED
  return entry.prompt ?? PROMPT_EMPTY
}

function SelectedChip() {
  return (
    <span className="inline-flex h-6 items-center gap-1.5 rounded-full border border-[hsl(var(--success))]/50 bg-[hsl(var(--success))]/15 px-2.5 text-xs text-foreground">
      <Check className="h-3 w-3 text-[hsl(var(--success))]" aria-hidden="true" />
      {SELECTED}
    </span>
  )
}

export function PersonaRow({ persona, selected, open, prompt, onSelect, onToggleOpen }: PersonaRowProps) {
  const promptId = `persona-prompt-${persona.id}`
  return (
    <li
      className={cn('min-w-0 self-start rounded-lg border', open && 'col-span-full', selected ? 'border-foreground bg-card' : 'border-border')}
      data-testid="persona-row"
    >
      <div className="flex flex-wrap items-center gap-3 px-4 py-3.5">
        <input
          type="radio"
          name="persona-choice"
          checked={selected}
          onChange={onSelect}
          aria-label={persona.name}
          className="accent-foreground"
        />
        <div className="min-w-[10rem] flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-sm font-medium text-foreground">{persona.name}</span>
            {persona.category && <Badge variant="outline" className="text-xs">{persona.category}</Badge>}
          </div>
          {persona.line && <p className="truncate text-xs text-muted-foreground">{persona.line}</p>}
          {persona.suggestedTemperature !== null && (
            <p className="text-xs text-muted-foreground">{temperatureLine(persona.suggestedTemperature)}</p>
          )}
        </div>
        {selected && <SelectedChip />}
        <Button type="button" variant="outline" size="sm" aria-expanded={open} aria-controls={promptId} onClick={onToggleOpen}>
          {open ? HIDE_PROMPT : SHOW_PROMPT}
        </Button>
      </div>
      {open && (
        <div id={promptId} className="mx-4 mb-4 whitespace-pre-line rounded-lg bg-secondary px-4 py-3.5 font-mono text-[13px] leading-relaxed text-foreground">
          {promptText(prompt)}
        </div>
      )}
    </li>
  )
}

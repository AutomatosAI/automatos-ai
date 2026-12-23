'use client'

/** PRD-291 §4.3 — the three Persona choices: No persona, Predefined, Custom. */
import { cn } from '@/lib/utils'
import { READABLE_CLASS, TileGrid } from '@/components/shared/page/columns'
import { SECTION_HEADING } from '@/components/shared/page/page-parts'
import { MODE_HINTS, MODE_LABELS, PERSONA_LEAD, PERSONA_TITLE } from './persona-copy'
import { PERSONA_MODES } from './persona-model'
import type { PersonaMode } from './persona-model'

export interface PersonaModePickerProps {
  readonly mode: PersonaMode
  onChange(mode: PersonaMode): void
}

export function PersonaModePicker({ mode, onChange }: PersonaModePickerProps) {
  return (
    <fieldset className="flex flex-col gap-3 border-0 p-0">
      <legend className={cn('mb-1.5', SECTION_HEADING)}>{PERSONA_TITLE}</legend>
      <p className={`mb-1.5 text-xs text-muted-foreground ${READABLE_CLASS}`}>{PERSONA_LEAD}</p>
      <TileGrid tile="small" testId="persona-mode-grid">
        {PERSONA_MODES.map((option) => (
          <label
            key={option}
            className={cn(
              'flex cursor-pointer items-start gap-3 rounded-lg border px-4 py-3.5',
              option === mode ? 'border-foreground bg-card' : 'border-border',
            )}
          >
            <input
              type="radio"
              name="persona-mode"
              value={option}
              checked={option === mode}
              aria-label={MODE_LABELS[option]}
              aria-describedby={`persona-mode-${option}-hint`}
              onChange={() => onChange(option)}
              className="mt-1 accent-foreground"
            />
            <span>
              <span className="block text-sm font-medium text-foreground">{MODE_LABELS[option]}</span>
              <span id={`persona-mode-${option}-hint`} className="text-xs text-muted-foreground">{MODE_HINTS[option]}</span>
            </span>
          </label>
        ))}
      </TileGrid>
    </fieldset>
  )
}

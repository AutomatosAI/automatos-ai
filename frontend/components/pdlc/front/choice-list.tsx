'use client'

import type { ReactNode } from 'react'

import { cn } from '@/lib/utils'
import { FRONT_LIST } from './front-parts'

export interface Choice {
  readonly id: string
  readonly label: string
  /** On the right, quietly: when it changed, say. */
  readonly aside?: ReactNode
  /** Under the label. */
  readonly under?: ReactNode
  readonly disabled?: boolean
}

export interface ChoiceListProps {
  /** Read aloud before the choices; not drawn, the page's title says it. */
  readonly legend: string
  readonly name: string
  readonly choices: readonly Choice[]
  readonly picked: string | null
  readonly onPick: (id: string) => void
  readonly disabled?: boolean
}

/** One choice from a list, in rows big enough for a thumb. */
export function ChoiceList({ legend, name, choices, picked, onPick, disabled = false }: ChoiceListProps) {
  return (
    <fieldset className={cn(FRONT_LIST, 'm-0 min-w-0 p-0')} disabled={disabled}>
      <legend className="sr-only">{legend}</legend>
      {choices.map((choice) => (
        <label
          key={choice.id}
          className={cn(
            'flex min-h-[64px] flex-wrap items-center gap-x-4 gap-y-1 px-4 py-3 sm:px-6',
            choice.disabled ? 'cursor-default' : 'cursor-pointer hover:bg-muted/40',
            picked === choice.id && 'bg-muted/50',
          )}
        >
          <input
            type="radio"
            name={name}
            value={choice.id}
            checked={picked === choice.id}
            disabled={choice.disabled}
            onChange={() => onPick(choice.id)}
            className="h-5 w-5 shrink-0 accent-foreground"
          />
          <span className="min-w-0 flex-[1_1_160px] break-words text-base font-medium">
            {choice.label}
            {choice.under && <span className="block text-sm font-normal text-muted-foreground">{choice.under}</span>}
          </span>
          {choice.aside && <span className="text-sm text-muted-foreground">{choice.aside}</span>}
        </label>
      ))}
    </fieldset>
  )
}

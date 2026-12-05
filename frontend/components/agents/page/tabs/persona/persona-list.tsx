'use client'

/** PRD-291 §4.3 — the predefined personas: a category filter and one row per persona. */
import { useState } from 'react'

import { cn } from '@/lib/utils'
import { TileGrid } from '@/components/shared/page/columns'
import { ALL_CATEGORIES, FILTER_LABEL, LIST_FAILED, LIST_LOADING, noPersonasIn } from './persona-copy'
import { filterPersonas, personaCategories } from './persona-model'
import type { PersonaSummary } from './persona-model'
import { PersonaRow } from './persona-row'
import type { PersonaList as PersonaListRead, PersonaPrompts } from './use-persona-load'

export interface PersonaListProps {
  readonly list: PersonaListRead
  readonly selectedId: string | null
  readonly prompts: PersonaPrompts
  onSelect(personaId: string): void
}

function FilterChip({ label, pressed, onPress }: { label: string; pressed: boolean; onPress(): void }) {
  return (
    <button
      type="button"
      aria-pressed={pressed}
      onClick={onPress}
      className={cn(
        'inline-flex h-[26px] items-center rounded-full px-2.5 text-xs',
        pressed ? 'bg-foreground text-background' : 'bg-muted text-foreground',
      )}
    >
      {label}
    </button>
  )
}

function CategoryFilter({ items, category, onChange }: {
  items: readonly PersonaSummary[]; category: string | null; onChange(category: string | null): void
}) {
  return (
    <div role="group" aria-label={FILTER_LABEL} className="flex flex-wrap items-center gap-2">
      <span className="mr-1 text-xs text-muted-foreground">{FILTER_LABEL}</span>
      <FilterChip label={ALL_CATEGORIES} pressed={category === null} onPress={() => onChange(null)} />
      {personaCategories(items).map((item) => (
        <FilterChip key={item} label={item} pressed={category === item} onPress={() => onChange(item)} />
      ))}
    </div>
  )
}

export function PersonaList({ list, selectedId, prompts, onSelect }: PersonaListProps) {
  const [category, setCategory] = useState<string | null>(null)
  const [openId, setOpenId] = useState<string | null>(null)

  if (list.state === 'loading') return <p className="text-sm text-muted-foreground" role="status">{LIST_LOADING}</p>
  if (list.state === 'failed') return <p className="text-sm text-destructive" role="alert">{LIST_FAILED}</p>

  const toggleOpen = (personaId: string) => {
    const opening = openId !== personaId
    setOpenId(opening ? personaId : null)
    if (opening) void prompts.fetchPrompt(personaId)
  }
  const rows = filterPersonas(list.items, category)
  return (
    <div className="flex flex-col gap-4">
      <CategoryFilter items={list.items} category={category} onChange={setCategory} />
      {rows.length === 0 ? (
        <p className="py-6 text-center text-sm text-muted-foreground">{noPersonasIn(category)}</p>
      ) : (
        <TileGrid as="ul" testId="persona-grid">
          {rows.map((persona) => (
            <PersonaRow
              key={persona.id}
              persona={persona}
              selected={persona.id === selectedId}
              open={persona.id === openId}
              prompt={prompts.prompts[persona.id]}
              onSelect={() => onSelect(persona.id)}
              onToggleOpen={() => toggleOpen(persona.id)}
            />
          ))}
        </TileGrid>
      )}
    </div>
  )
}

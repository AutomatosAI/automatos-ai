'use client'

/**
 * PRD-291 §4.3 — the predefined personas: a category filter and one row per persona, the first rows of them and
 * then "Show more". For an agent that has one, that persona is first and the others are in a card that starts
 * closed (PRD-315 6.4); for an agent that has none, choosing one is what the person came for, so they are all shown.
 */
import { useState } from 'react'
import type { ReactNode } from 'react'

import { cn } from '@/lib/utils'
import { TOUCH_TARGET } from '@/components/shared/fold/chips'
import { SettingsCard } from '@/components/shared/fold/settings-card'
import { ShowMore, useFirstRows } from '@/components/shared/fold/show-more'
import { useCardState } from '@/components/shared/fold/use-card-state'
import { TileGrid } from '@/components/shared/page/columns'
import {
  ALL_CATEGORIES, FILTER_LABEL, LIST_FAILED, LIST_LOADING, OTHER_PERSONAS_TITLE, noPersonasIn, otherPersonasSummary,
} from './persona-copy'
import { filterPersonas, personaCategories } from './persona-model'
import type { PersonaSummary } from './persona-model'
import { PersonaRow } from './persona-row'
import type { PersonaList as PersonaListRead, PersonaPrompts } from './use-persona-load'

export interface PersonaListProps {
  readonly list: PersonaListRead
  readonly selectedId: string | null
  /** The persona the agent has now; null when it has none. */
  readonly savedId: string | null
  readonly prompts: PersonaPrompts
  onSelect(personaId: string): void
}

const OTHERS_CARD = 'others'
const CARDS: readonly string[] = [OTHERS_CARD]
/** The name the card's state is kept under in this browser. */
const KEPT_AS = 'agent.persona'
/** How many personas a list shows first: whole rows of two or three tiles. */
const FIRST_PERSONAS = 12

function FilterChip({ label, pressed, onPress }: { label: string; pressed: boolean; onPress(): void }) {
  return (
    <button
      type="button"
      aria-pressed={pressed}
      onClick={onPress}
      className={cn(
        'inline-flex h-[26px] items-center rounded-full px-2.5 text-xs',
        TOUCH_TARGET,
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

type DrawRow = (persona: PersonaSummary) => ReactNode

/** A category filter over the given personas, and their rows. */
function PersonaPicker({ items, drawRow }: { items: readonly PersonaSummary[]; drawRow: DrawRow }) {
  const [category, setCategory] = useState<string | null>(null)
  const rows = useFirstRows(filterPersonas(items, category), FIRST_PERSONAS)
  return (
    <div className="flex flex-col gap-4">
      <CategoryFilter items={items} category={category} onChange={setCategory} />
      {rows.total === 0 ? (
        <p className="py-6 text-center text-sm text-muted-foreground">{noPersonasIn(category)}</p>
      ) : (
        <div>
          <TileGrid as="ul" testId="persona-grid">{rows.shown.map(drawRow)}</TileGrid>
          <ShowMore list={rows} />
        </div>
      )}
    </div>
  )
}

/** The persona the agent has, then the others in their card. */
function FoldedPersonas({ has, others, selectedId, drawRow }: {
  has: PersonaSummary; others: readonly PersonaSummary[]; selectedId: string | null; drawRow: DrawRow
}) {
  const cards = useCardState(CARDS, 'closed', KEPT_AS)
  const picked = others.find((persona) => persona.id === selectedId) ?? null
  const line = otherPersonasSummary(others.length, picked?.name ?? null)
  return (
    <div className="flex flex-col gap-3">
      <TileGrid as="ul" testId="persona-has">{drawRow(has)}</TileGrid>
      {others.length > 0 && (
        <SettingsCard
          title={OTHER_PERSONAS_TITLE} description={line} summary={line} unsaved={picked !== null} testId="other-personas"
          {...cards.bind(OTHERS_CARD)}
        >
          <PersonaPicker items={others} drawRow={drawRow} />
        </SettingsCard>
      )}
    </div>
  )
}

export function PersonaList({ list, selectedId, savedId, prompts, onSelect }: PersonaListProps) {
  const [openId, setOpenId] = useState<string | null>(null)

  if (list.state === 'loading') return <p className="text-sm text-muted-foreground" role="status">{LIST_LOADING}</p>
  if (list.state === 'failed') return <p className="text-sm text-destructive" role="alert">{LIST_FAILED}</p>

  const toggleOpen = (personaId: string) => {
    const opening = openId !== personaId
    setOpenId(opening ? personaId : null)
    if (opening) void prompts.fetchPrompt(personaId)
  }
  const drawRow: DrawRow = (persona) => (
    <PersonaRow
      key={persona.id}
      persona={persona}
      selected={persona.id === selectedId}
      open={persona.id === openId}
      prompt={prompts.prompts[persona.id]}
      onSelect={() => onSelect(persona.id)}
      onToggleOpen={() => toggleOpen(persona.id)}
    />
  )
  const has = list.items.find((persona) => persona.id === savedId)
  if (!has) return <PersonaPicker items={list.items} drawRow={drawRow} />
  return (
    <FoldedPersonas has={has} others={list.items.filter((persona) => persona.id !== savedId)} selectedId={selectedId} drawRow={drawRow} />
  )
}

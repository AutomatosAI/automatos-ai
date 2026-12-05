'use client'

/**
 * PRD-294 §4.8 — the list's search box and category filter (both kept from the old Prompts tab). The server
 * filters: search matches the name, the slug and the description.
 */
import { Input } from '@/components/ui/input'
import { FOCUS_RING } from '@/components/settings/parts/chips'
import type { PromptCategory } from '@/lib/api/system-prompts'
import { cn } from '@/lib/utils'

import { ALL_CATEGORIES, CATEGORY_LABEL, SEARCH_LABEL, SEARCH_PLACEHOLDER, categoryWords } from './copy'
import type { PromptFilters } from './prompt-queries'

const CHOICE_CLASS = cn(
  'h-8 rounded-lg border px-3 text-xs font-medium text-foreground transition-colors',
  'aria-pressed:border-primary/60 aria-pressed:bg-primary/15 border-border bg-card hover:bg-secondary',
  FOCUS_RING,
)

export interface PromptFiltersProps {
  readonly filters: PromptFilters
  readonly categories: readonly PromptCategory[]
  readonly onChange: (next: PromptFilters) => void
}

export function PromptFiltersBar({ filters, categories, onChange }: PromptFiltersProps) {
  const choice = (category: string | null, label: string) => (
    <button
      key={category ?? ''} type="button" className={CHOICE_CLASS} aria-pressed={filters.category === category}
      onClick={() => onChange({ ...filters, category })}
    >
      {label}
    </button>
  )
  return (
    <div className="flex flex-col gap-3 py-3" data-testid="prompt-filters">
      <Input
        type="search" aria-label={SEARCH_LABEL} placeholder={SEARCH_PLACEHOLDER} value={filters.search}
        onChange={(event) => onChange({ ...filters, search: event.target.value })}
      />
      {categories.length > 0 && (
        <div role="group" aria-label={CATEGORY_LABEL} className="flex flex-wrap gap-1.5">
          {choice(null, ALL_CATEGORIES)}
          {categories.map((entry) => choice(entry.category, categoryWords(entry.category, entry.count)))}
        </div>
      )}
    </div>
  )
}

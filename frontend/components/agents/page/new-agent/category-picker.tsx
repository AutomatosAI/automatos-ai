'use client'

/**
 * PRD-291 §4.6 — Category, required, after the text fields: the create wizard's choices (`AGENT_CATEGORIES`, each with its
 * icon from `category-icon.tsx`), drawn as a set of radio tiles with the required sentence. General draws the same
 * choices as a list (`tabs/general/category-picker.tsx`), as the design has it.
 */
import { AGENT_CATEGORIES } from '@/lib/agent-constants'
import { cn } from '@/lib/utils'
import { CategoryIcon, useCategoryIcons } from '../category-icon'
import { TileGrid } from '@/components/shared/page/columns'
import { CATEGORY_HINT, CATEGORY_LABEL } from './new-agent-copy'

const RADIO_NAME = 'new-agent-category'
export const CATEGORY_ERROR_ID = 'new-agent-category-error'

export interface CategoryPickerProps {
  readonly value: string
  /** The sentence beside the field when it is required and empty; null otherwise. */
  readonly error: string | null
  onChange(category: string): void
}

export function CategoryPicker({ value, error, onChange }: CategoryPickerProps) {
  const icons = useCategoryIcons()
  return (
    <fieldset className="flex flex-col gap-2.5" aria-describedby={error ? CATEGORY_ERROR_ID : undefined} data-testid="new-agent-category">
      <legend className="mb-2.5 flex items-center gap-1.5 text-[13px] font-medium text-foreground">
        {CATEGORY_LABEL} <span aria-hidden="true">*</span>
        <span className="text-xs font-normal text-muted-foreground">{CATEGORY_HINT}</span>
      </legend>
      <TileGrid tile="xsmall" className="gap-2">
        {AGENT_CATEGORIES.map((category) => (
          <label key={category.id}
            className={cn('relative flex min-h-11 min-w-0 cursor-pointer items-center gap-2 rounded-md border px-2.5 py-1.5 text-sm text-foreground focus-within:ring-2 focus-within:ring-ring',
              value === category.id ? 'border-foreground bg-card' : 'border-border')}>
            <input type="radio" name={RADIO_NAME} value={category.id} checked={value === category.id}
              onChange={() => onChange(category.id)} className="absolute opacity-0" />
            <CategoryIcon fallback={category.icon} premium={icons[category.id]} />
            <span className="min-w-0 break-words leading-tight">{category.name}</span>
          </label>
        ))}
      </TileGrid>
      {error && <p id={CATEGORY_ERROR_ID} role="alert" className="text-xs text-destructive">{error}</p>}
    </fieldset>
  )
}

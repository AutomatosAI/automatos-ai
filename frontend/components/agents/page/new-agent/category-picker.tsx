'use client'

/**
 * PRD-290 §4.6 — Category, required and first: the create wizard's choices and icons (`AGENT_CATEGORIES`,
 * with the host's icon for a category where it has one), drawn as a set of radio tiles.
 */
import type { LucideIcon } from 'lucide-react'

import { PremiumIcon } from '@/components/shared'
import { useSystemIcons } from '@/hooks/use-system-config-api'
import { AGENT_CATEGORIES } from '@/lib/agent-constants'
import { cn } from '@/lib/utils'
import { CATEGORY_HINT, CATEGORY_LABEL } from './new-agent-copy'

const ICON_SIZE = 16
const RADIO_NAME = 'new-agent-category'
export const CATEGORY_ERROR_ID = 'new-agent-category-error'

export interface CategoryPickerProps {
  readonly value: string
  /** The sentence beside the field when it is required and empty; null otherwise. */
  readonly error: string | null
  onChange(category: string): void
}

function CategoryIcon({ fallback: Fallback, premium }: { readonly fallback: LucideIcon; readonly premium: string | undefined }) {
  if (premium) return <PremiumIcon name={premium} size={ICON_SIZE} />
  return <Fallback className="h-4 w-4 text-muted-foreground" aria-hidden="true" />
}

export function CategoryPicker({ value, error, onChange }: CategoryPickerProps) {
  const { data: iconMappings = {} } = useSystemIcons()
  const icons = iconMappings as Readonly<Record<string, string | undefined>>
  return (
    <fieldset className="flex flex-col gap-2.5" aria-describedby={error ? CATEGORY_ERROR_ID : undefined} data-testid="new-agent-category">
      <legend className="mb-2.5 flex items-center gap-1.5 text-[13px] font-medium text-foreground">
        {CATEGORY_LABEL} <span aria-hidden="true">*</span>
        <span className="text-xs font-normal text-muted-foreground">{CATEGORY_HINT}</span>
      </legend>
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        {AGENT_CATEGORIES.map((category) => (
          <label key={category.id}
            className={cn('relative flex h-11 cursor-pointer items-center gap-2.5 rounded-md border px-3 text-sm text-foreground focus-within:ring-2 focus-within:ring-ring',
              value === category.id ? 'border-foreground bg-card' : 'border-border')}>
            <input type="radio" name={RADIO_NAME} value={category.id} checked={value === category.id}
              onChange={() => onChange(category.id)} className="absolute opacity-0" />
            <CategoryIcon fallback={category.icon} premium={icons[category.id]} />
            {category.name}
          </label>
        ))}
      </div>
      {error && <p id={CATEGORY_ERROR_ID} role="alert" className="text-xs text-destructive">{error}</p>}
    </fieldset>
  )
}

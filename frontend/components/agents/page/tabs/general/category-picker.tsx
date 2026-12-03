'use client'

/**
 * PRD-290 §4.3 — the Category picker, moved from the Configure popup's General tab: a list of every category of
 * `AGENT_CATEGORIES`, each with its icon (`category-icon.tsx`). The New agent form draws the same choices as
 * tiles (`new-agent/category-picker.tsx`), as the design has it.
 */
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { AGENT_CATEGORIES } from '@/lib/agent-constants'
import { CategoryIcon, useCategoryIcons } from '../../category-icon'
import { CATEGORY_PLACEHOLDER } from './general-copy'
import { categoryById, categoryName } from './general-model'
import type { AgentCategory } from './general-model'

function CategoryWord({ category, premiumName }: { category: AgentCategory; premiumName: string | undefined }) {
  return (
    <span className="flex items-center gap-2">
      <CategoryIcon fallback={category.icon} premium={premiumName} />
      <span>{category.name}</span>
    </span>
  )
}

export interface CategoryPickerProps {
  readonly value: string
  readonly labelId: string
  onChange(value: string): void
}

export function CategoryPicker({ value, labelId, onChange }: CategoryPickerProps) {
  const icons = useCategoryIcons()
  const selected = categoryById(value)
  return (
    <Select value={value} onValueChange={onChange}>
      <SelectTrigger aria-labelledby={labelId} data-testid="category-picker">
        {selected ? <CategoryWord category={selected} premiumName={icons[selected.id]} /> : <SelectValue placeholder={CATEGORY_PLACEHOLDER} />}
      </SelectTrigger>
      <SelectContent>
        {AGENT_CATEGORIES.map((category) => (
          <SelectItem key={category.id} value={category.id}>
            <CategoryWord category={category} premiumName={icons[category.id]} />
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  )
}

/** The category as a viewer reads it, with the same icon. */
export function CategoryText({ value }: { value: string }) {
  const icons = useCategoryIcons()
  const category = categoryById(value)
  return category ? <CategoryWord category={category} premiumName={icons[category.id]} /> : <span>{categoryName(value)}</span>
}

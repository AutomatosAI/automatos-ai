'use client'

/**
 * PRD-290 §4.3 — the Category picker, moved from the Configure popup's General tab: every category of
 * `AGENT_CATEGORIES`, each with the host's icon for it (`system_icon_mappings`) or the list's own icon.
 * The popup coloured each icon with a fixed palette class; the page draws it in a token colour instead.
 */
import { PremiumIcon } from '@/components/shared'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { useSystemIcons } from '@/hooks/use-system-config-api'
import { AGENT_CATEGORIES } from '@/lib/agent-constants'
import { CATEGORY_PLACEHOLDER } from './general-copy'
import { categoryById, categoryName } from './general-model'
import type { AgentCategory } from './general-model'

const ICON_SIZE = 16
const ICON_CLASS = 'text-muted-foreground'

function CategoryWord({ category, premiumName }: { category: AgentCategory; premiumName: string | undefined }) {
  const FallbackIcon = category.icon
  return (
    <span className="flex items-center gap-2">
      {premiumName
        ? <PremiumIcon name={premiumName} size={ICON_SIZE} className={ICON_CLASS} />
        : <FallbackIcon className={`h-4 w-4 ${ICON_CLASS}`} aria-hidden="true" />}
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
  const { data: iconMappings = {} } = useSystemIcons()
  const icons = iconMappings as Readonly<Record<string, string | undefined>>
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
  const { data: iconMappings = {} } = useSystemIcons()
  const icons = iconMappings as Readonly<Record<string, string | undefined>>
  const category = categoryById(value)
  return category ? <CategoryWord category={category} premiumName={icons[category.id]} /> : <span>{categoryName(value)}</span>
}

'use client'

/**
 * PRD-286 Wave 2 — Name / Updated, the sort of Your apps. It sits in that section's heading row,
 * because it orders only that list: All apps stays in the server's order. Each style keeps the
 * look its toolbar gave it (Studio: the cc-seg pair; Classic: the pill Select).
 */
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import type { SortKey } from './app-view'

export type ToolsVariant = 'classic' | 'studio'

interface SortControlProps {
  readonly variant: ToolsVariant
  readonly sortBy: SortKey
  readonly onSort: (value: SortKey) => void
}

const OPTIONS: readonly { readonly value: SortKey; readonly label: string }[] = [
  { value: 'name', label: 'Name' },
  { value: 'updated', label: 'Updated' },
]

function isSortKey(value: string): value is SortKey {
  return OPTIONS.some((option) => option.value === value)
}

function StudioSort({ sortBy, onSort }: Omit<SortControlProps, 'variant'>) {
  return (
    <div className="cc-seg" role="group" aria-label="Sort">
      {OPTIONS.map((option) => (
        <button key={option.value} type="button" className={sortBy === option.value ? 'on' : ''} onClick={() => onSort(option.value)}>
          {option.label}
        </button>
      ))}
    </div>
  )
}

function ClassicSort({ sortBy, onSort }: Omit<SortControlProps, 'variant'>) {
  return (
    <Select value={sortBy} onValueChange={(value) => isSortKey(value) && onSort(value)}>
      <SelectTrigger aria-label="Sort" className="w-32 h-9 bg-secondary/50 rounded-full border-border/40 hover:border-primary/50 transition-colors">
        <SelectValue placeholder="Sort" />
      </SelectTrigger>
      <SelectContent>
        {OPTIONS.map((option) => (
          <SelectItem key={option.value} value={option.value}>{option.label}</SelectItem>
        ))}
      </SelectContent>
    </Select>
  )
}

export function SortControl({ variant, ...props }: SortControlProps) {
  return variant === 'studio' ? <StudioSort {...props} /> : <ClassicSort {...props} />
}

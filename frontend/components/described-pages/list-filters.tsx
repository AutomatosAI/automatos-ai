/**
 * PRD-288 §11.4 — a `RecordList`'s filters: one native select for each `choice` or `boolean` field the
 * document names (never a sensitive one), labelled with the field's label. The first option is "Any" (no
 * filter); a choice offers its choices as they are, a boolean Yes and No.
 */
import { ANY, NO, YES } from '@/lib/described-pages/labels'
import type { ListFilters } from '@/lib/described-pages/list-query'
import type { RecordField } from '@/lib/described-pages/types'
import { BOOLEAN_FILTER_VALUES } from '@/lib/described-pages/values'

import { NativeSelect, type SelectOption } from './native-select'

const ANY_OPTION: SelectOption = { value: '', text: ANY }
const BOOLEAN_OPTIONS: readonly SelectOption[] = [
  ANY_OPTION,
  { value: BOOLEAN_FILTER_VALUES.yes, text: YES },
  { value: BOOLEAN_FILTER_VALUES.no, text: NO },
]

/** A filter's options, or null for a field that cannot be a filter (a sensitive field never is one). */
export function filterOptions(field: RecordField): readonly SelectOption[] | null {
  if (field.sensitive) return null
  if (field.type === 'boolean') return BOOLEAN_OPTIONS
  if (field.type !== 'choice') return null
  return [ANY_OPTION, ...field.choices.map((choice) => ({ value: choice, text: choice }))]
}

interface ListFiltersProps {
  readonly idPrefix: string
  readonly fields: readonly RecordField[]
  readonly filters: ListFilters
  readonly onChange: (name: string, value: string) => void
}

export function ListFilterBar({ idPrefix, fields, filters, onChange }: ListFiltersProps) {
  const shown = fields.flatMap((field) => {
    const options = filterOptions(field)
    return options === null ? [] : [{ field, options }]
  })
  if (shown.length === 0) return null
  return (
    <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
      {shown.map(({ field, options }) => (
        <NativeSelect
          key={field.name}
          id={`${idPrefix}-filter-${field.name}`}
          label={field.label}
          value={filters[field.name] ?? ''}
          options={options}
          onChange={(value) => onChange(field.name, value)}
        />
      ))}
    </div>
  )
}

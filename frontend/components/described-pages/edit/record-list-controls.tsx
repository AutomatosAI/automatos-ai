'use client'

/**
 * PRD-288 Wave 3 (§11.7) — what a manager changes on a `RecordList`: which fields are columns, which
 * `choice` or `boolean` fields filter it, and how it is sorted. Each checkbox that would pass a cap
 * of §11.4 (1 to 8 columns, up to 6 filters) is disabled.
 */
import { Checkbox } from '@/components/ui/checkbox'
import {
  canAddColumn,
  canAddFilter,
  canRemoveColumn,
  setSort,
  toggleColumn,
  toggleFilter,
} from '@/lib/described-pages/edit/document-edits'
import {
  COLUMNS_HEADING,
  FILTERS_HEADING,
  NO_SORT_VALUE,
  SORT_ASCENDING,
  SORT_BY_ADDED,
  SORT_DESCENDING,
  SORT_HEADING,
  SORT_NONE,
} from '@/lib/described-pages/edit/labels'
import type { PageComponent, RecordTypeView } from '@/lib/described-pages/types'

import { NativeSelect, type SelectOption } from './native-select'
import type { ApplyEdit } from './edit-types'

type ListComponent = Extract<PageComponent, { readonly component: 'RecordList' }>

const FILTER_TYPES: ReadonlySet<string> = new Set(['choice', 'boolean'])
const SORTABLE_TYPES: ReadonlySet<string> = new Set(['text', 'number', 'date', 'datetime'])
const CREATED_AT = 'created_at'
const DEFAULT_ORDER = 'desc'

/** A sensitive field is not offered to filter or sort by, unless the page already uses it there (so it can be turned off). */
function sortOptions(type: RecordTypeView, current: string): readonly SelectOption[] {
  const fields = type.fields.filter((field) => SORTABLE_TYPES.has(field.type) && (!field.sensitive || field.name === current))
  return [
    { value: NO_SORT_VALUE, label: SORT_NONE },
    { value: CREATED_AT, label: SORT_BY_ADDED },
    ...fields.map((field) => ({ value: field.name, label: field.label })),
  ]
}

interface ControlsProps {
  readonly list: ListComponent
  readonly type: RecordTypeView
  readonly apply: ApplyEdit
}

function Columns({ list, type, apply }: ControlsProps) {
  const fields = type.fields.filter((field) => field.name !== type.title)
  return (
    <fieldset className="space-y-1">
      <legend className="text-xs font-medium text-foreground">{COLUMNS_HEADING}</legend>
      <div className="flex flex-wrap gap-x-4 gap-y-1">
        {fields.map((field) => {
          const on = list.columns.includes(field.name)
          const blocked = on ? !canRemoveColumn(list.columns) : !canAddColumn(list.columns)
          const id = `${list.id}-column-${field.name}`
          return (
            <div key={field.name} className="flex items-center gap-2">
              <Checkbox
                id={id}
                checked={on}
                disabled={blocked}
                onCheckedChange={() => apply((doc) => toggleColumn(doc, list.id, field.name))}
              />
              <label htmlFor={id} className="text-sm text-foreground">
                {field.label}
              </label>
            </div>
          )
        })}
      </div>
    </fieldset>
  )
}

function Filters({ list, type, apply }: ControlsProps) {
  const filters = list.filters ?? []
  const fields = type.fields.filter(
    (field) => FILTER_TYPES.has(field.type) && (!field.sensitive || filters.includes(field.name)),
  )
  if (fields.length === 0) return null
  return (
    <fieldset className="space-y-1">
      <legend className="text-xs font-medium text-foreground">{FILTERS_HEADING}</legend>
      <div className="flex flex-wrap gap-x-4 gap-y-1">
        {fields.map((field) => {
          const on = filters.includes(field.name)
          const id = `${list.id}-filter-${field.name}`
          return (
            <div key={field.name} className="flex items-center gap-2">
              <Checkbox
                id={id}
                checked={on}
                disabled={!on && !canAddFilter(filters)}
                onCheckedChange={() => apply((doc) => toggleFilter(doc, list.id, field.name))}
              />
              <label htmlFor={id} className="text-sm text-foreground">
                {field.label}
              </label>
            </div>
          )
        })}
      </div>
    </fieldset>
  )
}

function Sort({ list, type, apply }: ControlsProps) {
  const by = list.sort?.by ?? NO_SORT_VALUE
  const order = list.sort?.order ?? DEFAULT_ORDER
  const choose = (value: string) =>
    apply((doc) => setSort(doc, list.id, value === NO_SORT_VALUE ? undefined : { by: value, order }))
  const setOrder = (value: string) =>
    apply((doc) => setSort(doc, list.id, { by, order: value === 'asc' ? 'asc' : 'desc' }))
  return (
    <div className="space-y-1">
      <p className="text-xs font-medium text-foreground">{SORT_HEADING}</p>
      <div className="flex flex-wrap gap-2">
        <NativeSelect label={SORT_HEADING} value={by} options={sortOptions(type, by)} onChange={choose} className="w-48" />
        <NativeSelect
          label="Sort order"
          value={order}
          disabled={by === NO_SORT_VALUE}
          options={[
            { value: 'desc', label: SORT_DESCENDING },
            { value: 'asc', label: SORT_ASCENDING },
          ]}
          onChange={setOrder}
          className="w-56"
        />
      </div>
    </div>
  )
}

export function RecordListControls(props: ControlsProps) {
  return (
    <div className="space-y-3">
      <Columns {...props} />
      <Filters {...props} />
      <Sort {...props} />
    </div>
  )
}

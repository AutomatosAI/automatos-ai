/**
 * PRD-288 §11.3 and §11.4 — what a `RecordList` and a `Timeline` ask `GET /records/{type}` for.
 *
 * A list asks for one page at a time (`limit`, and the `cursor` of the page it is on), in the document's
 * `sort`, with the document's `where`, each filter the person set, and, when the document says `of`, the
 * record the address names. A timeline asks for its type's records newest first by its `at` field.
 */
import { fieldOf, filterValueOf, mergedWhere } from './values'
import type { ComponentOf, RecordTypeView, RecordsQuery, Where } from './types'

export const RECORD_LIST_PAGE_SIZE = 25
/** A timeline shows the newest records, up to the most one page may hold. */
export const TIMELINE_LIMIT = 100
/** A `record` field's choices: the referenced type's first records, by their title. */
export const RECORD_CHOICES_LIMIT = 100

/** The filters the person set, by field: '' is "Any". */
export type ListFilters = Readonly<Record<string, string>>

/** `{ [of]: recordId }` when the component is tied to the record the address names; {} otherwise. */
function ofRecord(of: string | undefined, recordId: string | null): Readonly<Record<string, string>> {
  return of !== undefined && recordId !== null ? { [of]: recordId } : {}
}

function withWhere(where: Where): { readonly where?: Where } {
  return Object.keys(where).length > 0 ? { where } : {}
}

/** The query of one page of a list. */
export function recordListQuery(
  component: ComponentOf<'RecordList'>,
  type: RecordTypeView,
  filters: ListFilters,
  cursor: string | null,
  recordId: string | null,
): RecordsQuery {
  const chosen = Object.fromEntries(
    (component.filters ?? []).map((name) => [name, filterValueOf(fieldOf(type, name), filters[name] ?? '')]),
  )
  const where = mergedWhere(component.where, { ...chosen, ...ofRecord(component.of, recordId) })
  return {
    limit: RECORD_LIST_PAGE_SIZE,
    ...(cursor === null ? {} : { cursor }),
    ...(component.sort === undefined ? {} : { sort: component.sort.by, order: component.sort.order }),
    ...withWhere(where),
  }
}

/** The query of a timeline: its records newest first by `at`. */
export function timelineQuery(component: ComponentOf<'Timeline'>, recordId: string | null): RecordsQuery {
  return {
    limit: TIMELINE_LIMIT,
    sort: component.at,
    order: 'desc',
    ...withWhere(ofRecord(component.of, recordId)),
  }
}

/** True when the component shows only what belongs to the addressed record, and the address names none. */
export function needsRecord(of: string | undefined, recordId: string | null): boolean {
  return of !== undefined && recordId === null
}

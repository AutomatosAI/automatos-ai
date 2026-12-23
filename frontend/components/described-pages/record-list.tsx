'use client'

/**
 * PRD-288 §11.4 — `RecordList`: a table of a type's records with the document's filters and a pager on
 * `next_cursor`, in the document's `sort`, with its `where` and, for `of`, only the records that belong to
 * the record the address names. A row opens the page `open` for its record; the page `create` shows as a
 * link named "New <type label>" for a caller who may change the type.
 *
 * The filters and the cursors walked through live in component state, never in the browser's storage.
 * Changing a filter goes back to the first page.
 */
import Link from 'next/link'
import { useId, useState } from 'react'

import { ErrorState, LoadingState } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { useModuleRecordList } from '@/hooks/use-module-records'
import { pageHref } from '@/lib/described-pages/address'
import { LOADING_RECORDS, NO_RECORDS, OPEN_A_RECORD_FIRST, newRecordLabel } from '@/lib/described-pages/labels'
import { needsRecord, recordListQuery, type ListFilters } from '@/lib/described-pages/list-query'
import type { ComponentOf, RecordTypeView } from '@/lib/described-pages/types'
import { fieldsOf } from '@/lib/described-pages/values'
import { themeErrorMessage } from '@/lib/theme-host/api'

import { ListFilterBar } from './list-filters'
import { Pager } from './pager'
import { RecordsTable, tableFields } from './records-table'
import { PartNote, gateType, useDescribedPage } from './scope'

type RecordListComponent = ComponentOf<'RecordList'>

function CreateLink({ component, type }: { component: RecordListComponent; type: RecordTypeView }) {
  const { pages } = useDescribedPage()
  const href = component.create === undefined ? null : pageHref(pages, component.create)
  if (href === null || !type.can_change) return null
  return (
    <Button asChild size="sm">
      <Link href={href}>{newRecordLabel(type.label)}</Link>
    </Button>
  )
}

type ListAnswer = ReturnType<typeof useModuleRecordList>

function ListResult({ list, component, type }: { list: ListAnswer; component: RecordListComponent; type: RecordTypeView }) {
  const { pages } = useDescribedPage()
  if (list.isLoading) return <LoadingState variant="inline" label={LOADING_RECORDS} />
  if (list.isError || list.data === undefined) {
    return <ErrorState description={themeErrorMessage(list.error)} onRetry={() => void list.refetch()} />
  }
  if (list.data.records.length === 0) return <PartNote>{NO_RECORDS}</PartNote>
  const open = component.open
  const hrefOf = (record: { id: string }) => (open === undefined ? null : pageHref(pages, open, record.id))
  return <RecordsTable type={type} fields={tableFields(type, component.columns)} records={list.data.records} hrefOf={hrefOf} />
}

function RecordListBody({ component, type }: { component: RecordListComponent; type: RecordTypeView }) {
  const { moduleId, recordId } = useDescribedPage()
  const idPrefix = useId()
  const [filters, setFilters] = useState<ListFilters>({})
  const [cursors, setCursors] = useState<readonly string[]>([])
  const waiting = needsRecord(component.of, recordId)
  const cursor = cursors.length > 0 ? cursors[cursors.length - 1] : null
  const list = useModuleRecordList(moduleId, component.type, recordListQuery(component, type, filters, cursor, recordId), !waiting)
  const nextCursor = list.data?.next_cursor ?? null

  const changeFilter = (name: string, value: string) => {
    setFilters((current) => ({ ...current, [name]: value }))
    setCursors([])
  }

  if (waiting) return <PartNote>{OPEN_A_RECORD_FIRST}</PartNote>
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <ListFilterBar idPrefix={idPrefix} fields={fieldsOf(type, component.filters ?? [])} filters={filters} onChange={changeFilter} />
        <CreateLink component={component} type={type} />
      </div>
      <ListResult list={list} component={component} type={type} />
      <Pager
        canGoBack={cursors.length > 0}
        canGoOn={nextCursor !== null}
        busy={list.isFetching}
        onBack={() => setCursors((current) => current.slice(0, -1))}
        onNext={() => setCursors((current) => (nextCursor === null ? current : [...current, nextCursor]))}
      />
    </div>
  )
}

export function RecordList({ component }: { component: RecordListComponent }) {
  const { records, recordId } = useDescribedPage()
  const gate = gateType(records, component.type, true)
  if ('note' in gate) return <PartNote>{gate.note}</PartNote>
  // keyed on the record in the address: a cursor walked for one record never goes with another's filter
  return <RecordListBody key={recordId ?? ''} component={component} type={gate.type} />
}

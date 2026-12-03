'use client'

/**
 * PRD-288 §11.4 — `Timeline`: a type's records as dated entries, newest first by the `at` field, each its
 * date, its `title` and its `body` (the shape of the Command Center's watch timeline). With `of`, only the
 * records that belong to the record the address names.
 */
import { ErrorState, LoadingState } from '@/components/shared'
import { useModuleRecordList } from '@/hooks/use-module-records'
import { LOADING_RECORDS, NO_ENTRIES, OPEN_A_RECORD_FIRST } from '@/lib/described-pages/labels'
import { needsRecord, timelineQuery } from '@/lib/described-pages/list-query'
import type { ComponentOf, ModuleRecord, RecordTypeView } from '@/lib/described-pages/types'
import { fieldOf, shownValue } from '@/lib/described-pages/values'
import { themeErrorMessage } from '@/lib/theme-host/api'

import { cellText } from './records-table'
import { PartNote, gateType, useDescribedPage } from './scope'

type TimelineComponent = ComponentOf<'Timeline'>

/** A field's value as plain text, or '' for a field the type does not have. */
function textOf(type: RecordTypeView, name: string | undefined, record: ModuleRecord): string {
  const field = name === undefined ? undefined : fieldOf(type, name)
  return field === undefined ? '' : cellText(field, record)
}

function Entry({ component, type, record }: { component: TimelineComponent; type: RecordTypeView; record: ModuleRecord }) {
  const body = textOf(type, component.body, record)
  return (
    <li className="space-y-1 border-l border-border pl-4">
      <span className="block text-xs text-muted-foreground">{shownValue(fieldOf(type, component.at), record.data[component.at])}</span>
      <span className="block text-sm font-medium text-foreground">{textOf(type, component.title, record)}</span>
      {body !== '' && <p className="whitespace-pre-line text-sm text-muted-foreground">{body}</p>}
    </li>
  )
}

function TimelineBody({ component, type }: { component: TimelineComponent; type: RecordTypeView }) {
  const { moduleId, recordId } = useDescribedPage()
  const waiting = needsRecord(component.of, recordId)
  const list = useModuleRecordList(moduleId, component.type, timelineQuery(component, recordId), !waiting)
  if (waiting) return <PartNote>{OPEN_A_RECORD_FIRST}</PartNote>
  if (list.isLoading) return <LoadingState variant="inline" label={LOADING_RECORDS} />
  if (list.isError || list.data === undefined) {
    return <ErrorState description={themeErrorMessage(list.error)} onRetry={() => void list.refetch()} />
  }
  if (list.data.records.length === 0) return <PartNote>{NO_ENTRIES}</PartNote>
  return (
    <ol className="space-y-4">
      {list.data.records.map((record) => (
        <Entry key={record.id} component={component} type={type} record={record} />
      ))}
    </ol>
  )
}

export function Timeline({ component }: { component: TimelineComponent }) {
  const { records } = useDescribedPage()
  const gate = gateType(records, component.type, true)
  if ('note' in gate) return <PartNote>{gate.note}</PartNote>
  return <TimelineBody component={component} type={gate.type} />
}

'use client'

/**
 * PRD-288 §11.4 — `Record`: the fields the document names of the record the address names, each a label
 * and its value as plain text (the local `MetaItem` idea of the board's task viewer). A sensitive field
 * left out for this caller says "Hidden from you" in place of a value. An address that names no record
 * says so in one sentence.
 */
import { ErrorState, LoadingState } from '@/components/shared'
import { useModuleRecord } from '@/hooks/use-module-records'
import { LOADING_RECORD, NO_RECORD_IN_ADDRESS } from '@/lib/described-pages/labels'
import type { ComponentOf, ModuleRecord, RecordField, RecordTypeView } from '@/lib/described-pages/types'
import { fieldsOf } from '@/lib/described-pages/values'
import { themeErrorMessage } from '@/lib/theme-host/api'

import { FieldValueView } from './record-ref'
import { PartNote, gateType, useDescribedPage } from './scope'

type RecordComponent = ComponentOf<'Record'>

export function FieldList({ fields, record }: { fields: readonly RecordField[]; record: ModuleRecord }) {
  return (
    <dl className="grid grid-cols-1 gap-4 sm:grid-cols-2">
      {fields.map((field) => (
        <div key={field.name} className="space-y-1">
          <dt className="text-xs uppercase tracking-wide text-muted-foreground">{field.label}</dt>
          <dd className="text-sm text-foreground">
            <FieldValueView field={field} record={record} />
          </dd>
        </div>
      ))}
    </dl>
  )
}

function RecordBody({ component, type, recordId }: { component: RecordComponent; type: RecordTypeView; recordId: string }) {
  const { moduleId } = useDescribedPage()
  const record = useModuleRecord(moduleId, component.type, recordId)
  if (record.isLoading) return <LoadingState variant="inline" label={LOADING_RECORD} />
  if (record.isError || record.data === undefined) {
    return <ErrorState description={themeErrorMessage(record.error)} onRetry={() => void record.refetch()} />
  }
  return <FieldList fields={fieldsOf(type, component.fields)} record={record.data} />
}

export function RecordDetail({ component }: { component: RecordComponent }) {
  const { records, recordId } = useDescribedPage()
  const gate = gateType(records, component.type, true)
  if ('note' in gate) return <PartNote>{gate.note}</PartNote>
  if (recordId === null) return <PartNote>{NO_RECORD_IN_ADDRESS}</PartNote>
  return <RecordBody component={component} type={gate.type} recordId={recordId} />
}

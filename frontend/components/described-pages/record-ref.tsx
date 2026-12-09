'use client'

/**
 * Resolves a `record`-type field's UUID value to the referenced record's title field, linking to that
 * record's detail page when the module declares one and the caller can read the target type. Falls back
 * to the raw record id while loading, when unreadable, or when the target record cannot be resolved.
 */
import Link from 'next/link'

import { useModuleRecord } from '@/hooks/use-module-records'
import { recordDetailHref } from '@/lib/described-pages/address'
import { HIDDEN_FROM_YOU } from '@/lib/described-pages/labels'
import type { ModuleRecord, RecordField } from '@/lib/described-pages/types'
import { isWithheld, recordTitle, shownValue, typeOf } from '@/lib/described-pages/values'

import { useDescribedPage } from './scope'

const REF_STALE_MS = 5 * 60_000

export function RecordRefValue({ targetTypeName, recordId }: { targetTypeName: string; recordId: string }) {
  const { moduleId, records, pages } = useDescribedPage()
  const targetType = records === null ? undefined : typeOf(records, targetTypeName)
  const canRead = targetType?.can_read === true
  const referenced = useModuleRecord(moduleId, targetTypeName, canRead ? recordId : null, { staleTime: REF_STALE_MS })
  if (canRead && referenced.isLoading) {
    return <span className="text-muted-foreground" title={recordId}>…</span>
  }
  if (canRead && referenced.isError) {
    return <span className="text-muted-foreground" title={recordId}>{recordId}</span>
  }
  const label = targetType !== undefined && referenced.data !== undefined
    ? recordTitle(targetType, referenced.data)
    : recordId
  const href = canRead ? recordDetailHref(pages, targetTypeName, recordId) : null
  if (href === null) return <>{label}</>
  return (
    <Link href={href} className="underline decoration-muted-foreground/50 underline-offset-4 hover:decoration-foreground">
      {label}
    </Link>
  )
}

/** One field value for display: plain text, or a resolved record reference link for `record` fields. */
export function FieldValueView({ field, record }: { field: RecordField; record: ModuleRecord }) {
  if (isWithheld(record, field.name)) return <>{HIDDEN_FROM_YOU}</>
  const raw = record.data[field.name]
  if (field.type === 'record' && field.of !== null && typeof raw === 'string' && raw !== '') {
    return <RecordRefValue targetTypeName={field.of} recordId={raw} />
  }
  return <>{shownValue(field, raw)}</>
}

'use client'

/**
 * PRD-288 §11.4 — a `RecordList`'s table: the type's title field first, then the document's columns, each
 * headed by its field's label. Each row holds the link that opens the record on the list's `open` page
 * and navigates to it on row click; a sensitive value left out for this caller says so.
 */
import Link from 'next/link'
import { useRouter } from 'next/navigation'
import type { MouseEvent } from 'react'

import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { HIDDEN_FROM_YOU } from '@/lib/described-pages/labels'
import type { ModuleRecord, RecordField, RecordTypeView } from '@/lib/described-pages/types'
import { fieldOf, fieldsOf, isWithheld, recordTitle, shownValue } from '@/lib/described-pages/values'

import { FieldValueView } from './record-ref'

const INTERACTIVE_SELECTOR = 'a, button, input, select, textarea, [role="button"], [role="link"]'

/** The title field, then each column the document names that the type has. */
export function tableFields(type: RecordTypeView, columns: readonly string[]): readonly RecordField[] {
  const title = fieldOf(type, type.title)
  const rest = fieldsOf(type, columns.filter((name) => name !== type.title))
  return title === undefined ? rest : [title, ...rest]
}

/** One value of a record as plain text. */
export function cellText(field: RecordField, record: ModuleRecord): string {
  return isWithheld(record, field.name) ? HIDDEN_FROM_YOU : shownValue(field, record.data[field.name])
}

interface RecordsTableProps {
  readonly type: RecordTypeView
  readonly fields: readonly RecordField[]
  readonly records: readonly ModuleRecord[]
  /** The address that opens a record, or null when the list opens nothing. */
  readonly hrefOf: (record: ModuleRecord) => string | null
}

function TitleCell({ type, field, record, href }: { type: RecordTypeView; field: RecordField; record: ModuleRecord; href: string | null }) {
  const text = isWithheld(record, field.name) ? HIDDEN_FROM_YOU : recordTitle(type, record)
  return (
    <TableCell className="font-medium text-foreground">
      {href === null ? text : <Link href={href} className="underline-offset-4 hover:underline">{text}</Link>}
    </TableCell>
  )
}

function shouldNavigateRow(event: MouseEvent<HTMLTableRowElement>): boolean {
  if (event.defaultPrevented || event.button !== 0) return false
  if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return false
  if (typeof window !== 'undefined' && (window.getSelection()?.toString() ?? '') !== '') return false
  const target = event.target as HTMLElement | null
  return target?.closest(INTERACTIVE_SELECTOR) === null
}

function RecordRow({
  type,
  fields,
  record,
  href,
  onNavigate,
}: {
  type: RecordTypeView
  fields: readonly RecordField[]
  record: ModuleRecord
  href: string | null
  onNavigate: (href: string) => void
}) {
  const [first, ...rest] = fields
  return (
    <TableRow
      data-testid={`dp-row-${record.id}`}
      className={href === null ? undefined : 'cursor-pointer'}
      onClick={href === null ? undefined : (event) => { if (shouldNavigateRow(event)) onNavigate(href) }}
    >
      {first !== undefined && <TitleCell type={type} field={first} record={record} href={href} />}
      {rest.map((field) => (
        <TableCell key={field.name} className="text-muted-foreground">
          <FieldValueView field={field} record={record} />
        </TableCell>
      ))}
    </TableRow>
  )
}

export function RecordsTable({ type, fields, records, hrefOf }: RecordsTableProps) {
  const router = useRouter()
  return (
    <div className="rounded-xl border border-border">
      <Table>
        <TableHeader>
          <TableRow>
            {fields.map((field) => (
              <TableHead key={field.name}>{field.label}</TableHead>
            ))}
          </TableRow>
        </TableHeader>
        <TableBody>
          {records.map((record) => (
            <RecordRow
              key={record.id}
              type={type}
              fields={fields}
              record={record}
              href={hrefOf(record)}
              onNavigate={(href) => router.push(href)}
            />
          ))}
        </TableBody>
      </Table>
    </div>
  )
}

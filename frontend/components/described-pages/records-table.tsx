/**
 * PRD-288 §11.4 — a `RecordList`'s table: the type's title field first, then the document's columns, each
 * headed by its field's label. Each row holds the link that opens the record on the list's `open` page,
 * and every value is plain text; a sensitive value left out for this caller says so.
 */
import Link from 'next/link'

import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { HIDDEN_FROM_YOU } from '@/lib/described-pages/labels'
import type { ModuleRecord, RecordField, RecordTypeView } from '@/lib/described-pages/types'
import { fieldOf, fieldsOf, isWithheld, recordTitle, shownValue } from '@/lib/described-pages/values'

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

function RecordRow({ type, fields, record, href }: { type: RecordTypeView; fields: readonly RecordField[]; record: ModuleRecord; href: string | null }) {
  const [first, ...rest] = fields
  return (
    <TableRow data-testid={`dp-row-${record.id}`}>
      {first !== undefined && <TitleCell type={type} field={first} record={record} href={href} />}
      {rest.map((field) => (
        <TableCell key={field.name} className="text-muted-foreground">
          {cellText(field, record)}
        </TableCell>
      ))}
    </TableRow>
  )
}

export function RecordsTable({ type, fields, records, hrefOf }: RecordsTableProps) {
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
            <RecordRow key={record.id} type={type} fields={fields} record={record} href={hrefOf(record)} />
          ))}
        </TableBody>
      </Table>
    </div>
  )
}

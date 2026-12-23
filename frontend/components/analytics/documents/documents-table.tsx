'use client'

import { useMemo, useState } from 'react'
import { ArrowUpDown, FileText } from 'lucide-react'

import { ListEnd } from '@/components/shared/list-end'
import { StateChip, TOUCH_TARGET } from '@/components/shared/fold/chips'
import { Badge } from '@/components/ui/badge'
import { Card } from '@/components/ui/card'
import type { AnalyticsDocument } from '@/hooks/unified-analytics/documents'
import { useMoreDocuments } from '@/hooks/use-unified-analytics'
import { cn } from '@/lib/utils'
import { TablePager, usePagedRows } from '../table-pager'
import { FIRST_SORT, sortAfterPress, sortedDocuments, type Sort, type SortField } from './sort-documents'

const TAGS_SHOWN = 3
const BYTES_PER_UNIT = 1024
const SIZE_UNITS = ['B', 'KB', 'MB', 'GB']
const PLAIN_HEAD = 'text-xs font-medium text-muted-foreground'

interface Column {
  readonly label: string
  /** The column can be sorted by. */
  readonly field?: SortField
  /** Left out on a narrower screen. */
  readonly className?: string
}

const COLUMNS: readonly Column[] = [
  { label: 'Name', field: 'name' },
  { label: 'Type', className: 'hidden md:table-cell' },
  { label: 'Size', field: 'size' },
  { label: 'Last Accessed', field: 'lastAccessed' },
  { label: 'RAG Queries', field: 'ragQueries', className: 'hidden lg:table-cell' },
  { label: 'Tags', className: 'hidden lg:table-cell' },
]

function formatFileSize(bytes: number): string {
  if (!bytes) return '0 B'
  const unit = Math.min(Math.floor(Math.log(bytes) / Math.log(BYTES_PER_UNIT)), SIZE_UNITS.length - 1)
  return `${parseFloat((bytes / BYTES_PER_UNIT ** unit).toFixed(1))} ${SIZE_UNITS[unit]}`
}

function ariaSort(sort: Sort, field: SortField | undefined): 'ascending' | 'descending' | undefined {
  if (field === undefined || sort.field !== field) return undefined
  return sort.direction === 'asc' ? 'ascending' : 'descending'
}

function TableHead({ sort, onSort }: { readonly sort: Sort; readonly onSort: (field: SortField) => void }) {
  return (
    <thead>
      <tr className="border-b border-border/50">
        {COLUMNS.map(({ label, field, className }) => (
          <th key={label} scope="col" aria-sort={ariaSort(sort, field)} className={cn('px-4 py-3 text-left', className)}>
            {field === undefined ? <span className={PLAIN_HEAD}>{label}</span> : (
              <button
                type="button"
                onClick={() => onSort(field)}
                className={cn(PLAIN_HEAD, 'flex items-center gap-1 transition-colors hover:text-foreground', TOUCH_TARGET)}
              >
                {label}<ArrowUpDown className="h-3 w-3" aria-hidden="true" />
              </button>
            )}
          </th>
        ))}
      </tr>
    </thead>
  )
}

function Tags({ tags }: { readonly tags: readonly string[] }) {
  if (tags.length === 0) return <span className="text-xs text-muted-foreground">No tags</span>
  return (
    <div className="flex flex-wrap gap-1">
      {tags.slice(0, TAGS_SHOWN).map((tag, index) => (
        <Badge key={`${index}:${tag}`} variant="secondary" className="text-xs">{tag}</Badge>
      ))}
    </div>
  )
}

function DocumentRow({ document }: { readonly document: AnalyticsDocument }) {
  return (
    <tr className="border-b border-border/30 transition-colors last:border-b-0 hover:bg-secondary/20">
      {/* A file's name is often one long word: it breaks anywhere, so it never widens the table. */}
      <td className="px-4 py-3 text-sm font-medium [overflow-wrap:anywhere]">{document.name}</td>
      <td className="hidden px-4 py-3 md:table-cell"><Badge variant="outline" className="text-xs">{document.type}</Badge></td>
      <td className="whitespace-nowrap px-4 py-3 text-sm">{formatFileSize(document.size)}</td>
      <td className="px-4 py-3 text-sm">
        {document.lastAccessed
          ? new Date(document.lastAccessed).toLocaleDateString()
          : <StateChip tone="warning">Never used</StateChip>}
      </td>
      <td className="hidden px-4 py-3 text-sm lg:table-cell">{document.ragQueries}</td>
      <td className="hidden px-4 py-3 lg:table-cell"><Tags tags={document.tags} /></td>
    </tr>
  )
}

function NoRows({ failed }: { readonly failed: boolean }) {
  return (
    <div className="flex flex-col items-center justify-center gap-2 py-12 text-muted-foreground">
      <FileText className="h-8 w-8 opacity-50" aria-hidden="true" />
      <p className="text-sm">{failed ? 'The documents did not load' : 'No documents found'}</p>
    </div>
  )
}

/** "1,942 documents"; the number of rows read when the server's own count could not be. */
function titleOf(count: number): string {
  return `${count.toLocaleString()} document${count === 1 ? '' : 's'}`
}

interface DocumentsTableProps {
  /** The latest documents, as the tab read them. */
  readonly documents: readonly AnalyticsDocument[]
  /** How many there are in all, as the server counts them; left out when it could not be read. */
  readonly total?: number
  readonly failed: boolean
}

/**
 * The documents people added, a page at a time (PRD-315 6.3): the title says how many there are in all, and the order
 * is over every document read, not over the page. Past what was read, the foot offers the next batch.
 */
export function DocumentsTable({ documents: first, total, failed }: DocumentsTableProps) {
  const [sort, setSort] = useState<Sort>(FIRST_SORT)
  const { documents, hasMore, busy, readMore } = useMoreDocuments(first, total)
  const sorted = useMemo(() => sortedDocuments(documents, sort), [documents, sort])
  const rows = usePagedRows(sorted)
  const onSort = (field: SortField) => {
    setSort((now) => sortAfterPress(now, field))
    rows.turnTo(0)
  }
  if (documents.length === 0) return <Card className="glass-card"><NoRows failed={failed} /></Card>
  return (
    <section aria-label="Documents" className="space-y-3" data-testid="analytics-documents-table">
      <h2 className="m-0 text-base font-semibold">{titleOf(total ?? documents.length)}</h2>
      <Card className="glass-card overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full">
            <TableHead sort={sort} onSort={onSort} />
            <tbody>{rows.shown.map((document) => <DocumentRow key={document.id} document={document} />)}</tbody>
          </table>
        </div>
      </Card>
      <TablePager rows={rows} label="Documents" />
      <ListEnd shown={documents.length} total={total} hasMore={hasMore} busy={busy} filtered onMore={readMore} />
    </section>
  )
}

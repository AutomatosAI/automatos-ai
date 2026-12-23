'use client'

import { useState } from 'react'
import { File, Search, Upload } from 'lucide-react'

import { EmptyState } from '@/components/shared'
import { useFirstRows } from '@/components/shared/fold/show-more'
import { ListEnd } from '@/components/shared/list-end'
import { ViewToggle } from '@/components/shared/view-toggle'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { useViewMode } from '@/hooks/use-view-mode'

import type { BackendDocument } from '../sections/types'

import { BulkTeamBar } from './bulk-team-bar'
import { SEARCH_FILES, UPLOAD_DOCUMENTS, VIEWER_READS_ONLY, listTitle, noMatchText } from './library-copy'
import { DocumentRow, DocumentTile, type DocumentHandlers } from './library-rows'

interface DocumentListProps extends DocumentHandlers {
  /** The documents loaded so far, newest first; `total` is how many there are, once the server has counted. */
  readonly documents: readonly BackendDocument[]
  readonly total?: number
  /** The server holds more than is loaded. */
  readonly hasMore: boolean
  readonly loadingMore: boolean
  readonly onShowMore: () => void
  /** What stands in place of the list before the first document. */
  readonly empty: { readonly title: string; readonly hint: string }
  readonly onUpload: () => void
  /** False for a viewer: Upload is disabled. */
  readonly canEdit: boolean
}

/** The documents ticked, and how each press changes them. */
function useSelection() {
  const [selected, setSelected] = useState<ReadonlySet<number>>(new Set<number>())
  return {
    selected,
    toggle: (id: number) =>
      setSelected((before) => (before.has(id) ? new Set([...before].filter((other) => other !== id)) : new Set([...before, id]))),
    clear: () => setSelected(new Set<number>()),
  }
}

function NothingYet({ empty, onUpload, canEdit }: Pick<DocumentListProps, 'empty' | 'onUpload' | 'canEdit'>) {
  return (
    <Card className="glass-card">
      <EmptyState
        icon={File}
        title={empty.title}
        description={empty.hint}
        action={(
          <Button onClick={onUpload} disabled={!canEdit} title={canEdit ? undefined : VIEWER_READS_ONLY}>
            <Upload className="w-4 h-4 mr-2" aria-hidden="true" />
            {UPLOAD_DOCUMENTS}
          </Button>
        )}
      />
    </Card>
  )
}

/**
 * PRD-315 4.11: the documents themselves, newest first: the first twenty, then "Show more" brings twenty more from
 * those loaded, and the server's next page once all of those are shown. The search covers the documents loaded, and
 * says so while there are more. The page's team filter has been applied by the server.
 */
export function DocumentList({ documents, total, hasMore, loadingMore, onShowMore, empty, onUpload, canEdit, ...handlers }: DocumentListProps) {
  const [viewMode, setViewMode] = useViewMode('documents', 'list')
  const [term, setTerm] = useState('')
  const { selected, toggle, clear } = useSelection()
  const searching = term.trim() !== ''
  const matches = searching ? documents.filter(({ filename }) => filename.toLowerCase().includes(term.trim().toLowerCase())) : documents
  const rows = useFirstRows(matches)
  /** Loaded documents not drawn yet. */
  const moreLoaded = rows.shown.length < rows.total

  if (documents.length === 0 && !hasMore) return <NothingYet empty={empty} onUpload={onUpload} canEdit={canEdit} />

  const Item = viewMode === 'list' ? DocumentRow : DocumentTile
  const showMore = () => {
    rows.showMore()
    if (!moreLoaded) onShowMore()
  }
  const counted = total ?? (hasMore ? undefined : documents.length)
  // A search with every match on screen says how many documents it looked through; else the foot counts rows.
  const lookedThrough = searching && !moreLoaded
  return (
    <div className="space-y-4">
      <BulkTeamBar selectedIds={selected} onClear={clear} />
      <Card className="glass-card">
        <CardHeader className="flex-row flex-wrap items-center justify-between gap-3 space-y-0 pb-4">
          <CardTitle className="text-lg">{listTitle(searching ? matches.length : counted)}</CardTitle>
          <div className="flex min-w-0 flex-1 basis-56 items-center gap-3 sm:max-w-md">
            <div className="relative flex-1">
              <Search className="pointer-events-none z-10 absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground" aria-hidden="true" />
              <Input aria-label="Search files" placeholder={SEARCH_FILES} value={term} onChange={(event) => setTerm(event.target.value)} className="pl-10 bg-secondary/50" />
            </div>
            <ViewToggle value={viewMode} onChange={setViewMode} />
          </div>
        </CardHeader>
        <CardContent>
          {matches.length === 0 ? (
            <p className="py-8 text-center text-muted-foreground">{noMatchText(documents.length, hasMore)}</p>
          ) : (
            <ul aria-label="Documents" className={viewMode === 'list' ? 'space-y-2' : 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4'}>
              {rows.shown.map((document) => (
                <Item key={document.id} document={document} selected={selected.has(document.id)} onToggle={toggle} {...handlers} />
              ))}
            </ul>
          )}
          <ListEnd
            shown={lookedThrough ? documents.length : rows.shown.length}
            total={searching && moreLoaded ? rows.total : counted}
            filtered={lookedThrough}
            hasMore={moreLoaded || hasMore}
            busy={loadingMore}
            onMore={showMore}
          />
        </CardContent>
      </Card>
    </div>
  )
}

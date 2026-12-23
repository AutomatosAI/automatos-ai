'use client'

/** One document in the Library: a row of the list, or a tile of the grid, with the same menu and marks. */
import { CheckCircle, Clock, Download, Eye, File, FileText, MoreVertical, Trash2, XCircle, type LucideIcon } from 'lucide-react'

import { FOCUS_RING, TOUCH_TARGET } from '@/components/shared/fold/chips'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { Checkbox } from '@/components/ui/checkbox'
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { dateValue } from '@/lib/dashboards/format'
import { cn, formatFileSize } from '@/lib/utils'

import { documentProgress } from '../sections/document-status'
import type { BackendDocument } from '../sections/types'

import { chunksText } from './library-copy'
import { syncedFrom } from './storage-sources'

const PARTIAL_HINT = "Part of this file's text did not make it into the knowledge base, so agents cannot find what is missing. Upload the file again to index it in full, then remove this copy."

const TYPE_ICONS: Readonly<Record<string, LucideIcon>> = { pdf: FileText, docx: FileText, xlsx: FileText, csv: FileText }

export interface DocumentHandlers {
  readonly onViewDetails: (id: number) => void
  readonly onDownload: (id: number, filename: string) => void
  readonly onDelete: (id: number, filename: string) => void
}

interface LibraryItemProps extends DocumentHandlers {
  readonly document: BackendDocument
  readonly selected: boolean
  readonly onToggle: (id: number) => void
}

function typeIcon(document: BackendDocument): LucideIcon {
  return TYPE_ICONS[(document.file_type ?? '').toLowerCase()] ?? File
}

/** "PDF · 2.4 KB · 7 Dec · From Dropbox": what is known of the file, in one line. */
function detailsLine(document: BackendDocument): string {
  const drive = syncedFrom(document.created_by)
  return [
    document.file_type?.toUpperCase(),
    document.file_size ? formatFileSize(document.file_size) : null,
    document.upload_date ? dateValue(document.upload_date, false) : null,
    drive === null ? null : `From ${drive}`,
  ].filter(Boolean).join(' · ')
}

/** Presses inside the menu stay in it: a tile opens the document wherever else it is pressed. */
const stayInside = (event: { stopPropagation: () => void }) => event.stopPropagation()

function DocumentMenu({ document, onViewDetails, onDownload, onDelete }: DocumentHandlers & { readonly document: BackendDocument }) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button aria-label={`Actions for ${document.filename}`} variant="ghost" size="icon" className={cn('h-8 w-8 [@media(pointer:coarse)]:w-11', TOUCH_TARGET)} onClick={stayInside}>
          <MoreVertical className="w-4 h-4" aria-hidden="true" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" onClick={stayInside}>
        <DropdownMenuItem onClick={() => onViewDetails(document.id)}>
          <Eye className="w-4 h-4 mr-2" />
          View Details
        </DropdownMenuItem>
        <DropdownMenuItem onClick={() => onDownload(document.id, document.filename)}>
          <Download className="w-4 h-4 mr-2" />
          Download
        </DropdownMenuItem>
        <DropdownMenuItem className="text-destructive" onClick={() => onDelete(document.id, document.filename)}>
          <Trash2 className="w-4 h-4 mr-2" />
          Delete
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

/** Where the document stands: in the knowledge base with its chunks, on its way in, or failed. No status counts as in. */
function StatusMark({ document }: { readonly document: BackendDocument }) {
  const progress = documentProgress(document.status || 'completed')
  if (progress === 'failed') {
    return <Badge variant="destructive" className="text-xs"><XCircle className="w-3 h-3 mr-1" aria-hidden="true" />Failed</Badge>
  }
  if (progress === 'in-flight') {
    return <Badge variant="secondary" className="text-xs"><Clock className="w-3 h-3 mr-1" aria-hidden="true" />Processing</Badge>
  }
  return (
    <Badge variant="outline" className="text-xs bg-success/10 text-success border-success/20">
      <CheckCircle className="w-3 h-3 mr-1" aria-hidden="true" />
      {chunksText(document.chunk_count ?? 0)}
    </Badge>
  )
}

function Marks({ document }: { readonly document: BackendDocument }) {
  return (
    <>
      <StatusMark document={document} />
      {document.partial && (
        <Badge variant="outline" className="text-xs bg-warning/10 text-warning border-warning/20" title={PARTIAL_HINT}>
          Partial: {document.kept_pct}% kept
        </Badge>
      )}
    </>
  )
}

function Teams({ teams }: { readonly teams: readonly string[] | undefined }) {
  if (!teams || teams.length === 0) return null
  return (
    <div className="flex flex-wrap gap-1 mt-1">
      {teams.map((team) => <Badge key={team} variant="outline" className="text-[10px] px-1.5 py-0 h-4">{team}</Badge>)}
    </div>
  )
}

const NAME_CLASS = cn('block max-w-full truncate rounded-sm text-left hover:underline', FOCUS_RING)

/** A row of the list. Its name opens the details; on a phone the marks and the menu go under the name. */
export function DocumentRow({ document, selected, onToggle, ...handlers }: LibraryItemProps) {
  const TypeIcon = typeIcon(document)
  return (
    <li data-testid="library-document" className="flex flex-wrap items-center gap-x-3 gap-y-2 rounded-lg bg-secondary/30 px-4 py-3 transition-colors hover:bg-secondary/50">
      <Checkbox aria-label={`Select ${document.filename}`} checked={selected} onCheckedChange={() => onToggle(document.id)} />
      <TypeIcon className="w-5 h-5 text-warning shrink-0" aria-hidden="true" />
      <div className="min-w-0 flex-1 basis-40">
        <button type="button" title={document.filename} className={cn(NAME_CLASS, 'font-medium', TOUCH_TARGET)} onClick={() => handlers.onViewDetails(document.id)}>
          {document.filename}
        </button>
        <p className="text-xs text-muted-foreground">{detailsLine(document)}</p>
        <Teams teams={document.team_access} />
      </div>
      <div className="ml-auto flex flex-wrap items-center justify-end gap-2">
        <Marks document={document} />
        <DocumentMenu document={document} {...handlers} />
      </div>
    </li>
  )
}

/** A tile of the grid: a press anywhere on it but its box and its menu opens the details. */
export function DocumentTile({ document, selected, onToggle, ...handlers }: LibraryItemProps) {
  const TypeIcon = typeIcon(document)
  return (
    <li data-testid="library-document" className="min-w-0">
      <Card className="glass-card card-glow h-full cursor-pointer p-4 transition-all duration-300 hover:border-primary/20" onClick={() => handlers.onViewDetails(document.id)}>
        <div className="flex items-start justify-between mb-3">
          <div className="flex items-center gap-2">
            <Checkbox aria-label={`Select ${document.filename}`} checked={selected} onCheckedChange={() => onToggle(document.id)} onClick={stayInside} />
            <TypeIcon className="w-8 h-8 text-warning" aria-hidden="true" />
          </div>
          <DocumentMenu document={document} {...handlers} />
        </div>
        {/* The name is the button a keyboard reaches; its press is the tile's click. */}
        <button type="button" title={document.filename} className={cn(NAME_CLASS, 'text-sm font-semibold')}>{document.filename}</button>
        <p className="mb-2 mt-1 text-xs text-muted-foreground">{detailsLine(document)}</p>
        <Teams teams={document.team_access} />
        <div className="mt-2 flex flex-wrap items-center gap-2"><Marks document={document} /></div>
      </Card>
    </li>
  )
}

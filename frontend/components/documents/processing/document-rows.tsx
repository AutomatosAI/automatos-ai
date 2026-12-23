'use client'

import type { ReactNode } from 'react'
import { CheckCircle, FileText, Play, RefreshCw, XCircle } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent } from '@/components/ui/card'
import { dateValue } from '@/lib/dashboards/format'

import type { BackendDocument } from '../sections/types'

const BYTES_PER_MB = 1024 * 1024

interface RowProps {
  readonly document: BackendDocument
}

interface RunRowProps extends RowProps {
  /** Starts the document's processing, for the first time or again. */
  readonly onRun: (documentId: number) => void
  readonly busy: boolean
}

/** The icon, the name and the line under it, with what stands at the end of the row. */
function DocumentLine({ icon, name, detail, children }: { icon: ReactNode; name: ReactNode; detail: ReactNode; children: ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-3">
      <div className="flex items-center gap-3 min-w-0">
        {icon}
        <div className="min-w-0">
          <h4 className="font-medium break-words">{name}</h4>
          {detail}
        </div>
      </div>
      <div className="flex items-center gap-2 shrink-0">{children}</div>
    </div>
  )
}

export function WaitingRow({ document, onRun, busy }: RunRowProps) {
  const size = document.file_size ? `${(document.file_size / BYTES_PER_MB).toFixed(1)}MB` : 'Unknown size'
  return (
    <Card className="glass-card">
      <CardContent className="p-4">
        <DocumentLine
          icon={<FileText className="w-8 h-8 shrink-0 text-info" />}
          name={document.filename}
          detail={<p className="text-sm text-muted-foreground">{document.file_type} • {size}</p>}
        >
          <Badge variant="outline">Pending</Badge>
          <Button size="sm" onClick={() => onRun(document.id)} disabled={busy}>
            <Play className="w-4 h-4 mr-1" />
            Start
          </Button>
        </DocumentLine>
      </CardContent>
    </Card>
  )
}

export function FinishedRow({ document, onOpen }: RowProps & { readonly onOpen: (documentId: number) => void }) {
  const chunks = document.chunk_count ?? 0
  return (
    <Card
      className="glass-card card-glow cursor-pointer hover:border-primary/20 transition-all duration-300"
      onClick={() => onOpen(document.id)}
    >
      <CardContent className="p-4">
        <DocumentLine
          icon={<CheckCircle className="w-8 h-8 shrink-0 text-success" />}
          // The name is the button a keyboard reaches; its press is the card's click.
          name={<button type="button" className="text-left hover:underline">{document.filename}</button>}
          detail={document.processed_date ? (
            <p className="text-sm text-muted-foreground">Completed {dateValue(document.processed_date, true)}</p>
          ) : null}
        >
          <Badge variant="outline" className="text-success border-success">Completed</Badge>
          <Badge variant="secondary">{chunks === 1 ? '1 chunk' : `${chunks.toLocaleString()} chunks`}</Badge>
        </DocumentLine>
      </CardContent>
    </Card>
  )
}

export function FailedRow({ document, reason, onRun, busy }: RunRowProps & { readonly reason: string }) {
  return (
    <Card className="glass-card">
      <CardContent className="p-4 space-y-3">
        <DocumentLine
          icon={<XCircle className="w-8 h-8 shrink-0 text-destructive" />}
          name={document.filename}
          detail={<p className="text-sm text-destructive">{reason}</p>}
        >
          <Badge variant="destructive">Failed</Badge>
          <Button size="sm" variant="outline" onClick={() => onRun(document.id)} disabled={busy}>
            <RefreshCw className="w-4 h-4 mr-1" />
            Retry
          </Button>
        </DocumentLine>
        {document.processed_date ? (
          <p className="text-sm text-muted-foreground">Failed {dateValue(document.processed_date, true)}</p>
        ) : null}
      </CardContent>
    </Card>
  )
}

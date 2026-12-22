'use client'

import { Fragment, type ReactNode } from 'react'
import type { LucideIcon } from 'lucide-react'

import { ListEnd } from '@/components/shared/list-end'
import { ErrorState } from '@/components/shared'
import { Card, CardContent } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { useDocumentPages } from '@/hooks/use-document-lists'

import type { ListCount } from '../sections/document-status'
import type { BackendDocument } from '../sections/types'

import { PROGRESS_UNREAD } from './processing-copy'

const LOADING_ROWS = 3

export function LoadingRows() {
  return (
    <div role="status" aria-label="Loading documents" className="space-y-6">
      {Array.from({ length: LOADING_ROWS }, (_, index) => (
        <Card key={index} className="glass-card">
          <CardContent className="p-6">
            <div className="flex items-center justify-between mb-4">
              <Skeleton className="h-6 w-32" />
              <Skeleton className="h-6 w-16" />
            </div>
            <Skeleton className="h-4 w-full mb-2" />
            <Skeleton className="h-2 w-full" />
          </CardContent>
        </Card>
      ))}
    </div>
  )
}

interface EmptyCardProps {
  readonly icon: LucideIcon
  readonly tone?: string
  readonly title: string
  readonly text: string
}

export function EmptyCard({ icon: Icon, tone = 'text-muted-foreground', title, text }: EmptyCardProps) {
  return (
    <Card className="glass-card">
      <CardContent className="p-12 text-center">
        <Icon className={`w-16 h-16 mx-auto mb-4 ${tone}`} />
        <h3 className="text-lg font-semibold mb-2">{title}</h3>
        <p className="text-muted-foreground">{text}</p>
      </CardContent>
    </Card>
  )
}

interface ListedDocumentsProps {
  readonly team: string | null
  readonly listed: ListCount
  readonly pageSize: number
  readonly row: (document: BackendDocument, index: number) => ReactNode
}

/** One list's documents, read from the server a page at a time; the foot says how many there are (PRD-315 3.8). */
export function ListedDocuments({ team, listed, pageSize, row }: ListedDocumentsProps) {
  const pages = useDocumentPages({ team, statuses: listed.statuses, pageSize, total: listed.count })
  if (pages.loading) return <LoadingRows />
  if (pages.error) return <ErrorState title={PROGRESS_UNREAD} error={pages.error} onRetry={pages.retry} />
  return (
    <>
      {pages.documents.map((document, index) => <Fragment key={document.id}>{row(document, index)}</Fragment>)}
      <ListEnd
        shown={pages.documents.length}
        total={listed.count}
        hasMore={pages.hasMore}
        busy={pages.loadingMore}
        onMore={() => void pages.showMore()}
      />
    </>
  )
}

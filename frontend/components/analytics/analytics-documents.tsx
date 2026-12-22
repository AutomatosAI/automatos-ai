'use client'

import { AlertTriangle, FileText, HardDrive, Search } from 'lucide-react'

import { StatsBar, type StatItem } from '@/components/shared/stats-bar'
import { Card, CardContent } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { DOCUMENTS_LABEL } from '@/hooks/unified-analytics/documents'
import { periodWords } from '@/hooks/unified-analytics/shared'
import { useDocumentAnalyticsUnified } from '@/hooks/use-unified-analytics'
import { unlessUnread } from '@/lib/analytics-figures'
import { DocumentSearches } from './documents/document-searches'
import { DocumentsTable } from './documents/documents-table'
import { DocumentsNote } from './documents-note'
import { FiguresFailed, SomeFiguresFailed } from './read-failed'

interface Props {
  days: number
}

type DocumentData = NonNullable<ReturnType<typeof useDocumentAnalyticsUnified>['data']>

const LOADING_CARDS = 3

function DocumentsLoading() {
  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        {Array.from({ length: LOADING_CARDS }, (_, index) => (
          <Card key={index} className="glass-card"><CardContent className="p-6"><Skeleton className="h-8 w-16 mb-2" /><Skeleton className="h-4 w-24" /></CardContent></Card>
        ))}
      </div>
      <Skeleton className="h-64 w-full" />
    </div>
  )
}

function documentStats({ figures, failed, documents, ragQueries, neverAccessed }: DocumentData, days: number): StatItem[] {
  // The first read holds the latest documents only, so what is counted from it says so when there are more.
  const listed = documents.length < figures.total ? `Of the latest ${documents.length.toLocaleString()}` : null
  return [
    { label: DOCUMENTS_LABEL, value: unlessUnread(failed.totals, figures.total), icon: FileText, iconColor: 'text-primary', globalIconKey: 'global_document' },
    { label: 'Storage Used', value: unlessUnread(failed.totals, `${figures.storageMb.toFixed(1)} MB`), icon: HardDrive, iconColor: 'text-[hsl(var(--success))]', globalIconKey: 'global_storage' },
    { label: 'RAG Queries', value: unlessUnread(failed.usage, ragQueries), change: periodWords(days), icon: Search, iconColor: 'text-[hsl(var(--info))]' },
    { label: 'Never Accessed', value: unlessUnread(failed.documents, neverAccessed), change: (!failed.documents && listed) || 'Unused by RAG', icon: AlertTriangle, iconColor: neverAccessed ? 'text-yellow-400' : 'text-[hsl(var(--success))]' },
  ]
}

function NeverRead({ count }: { readonly count: number }) {
  if (count === 0) return null
  return (
    <Card className="glass-card border-yellow-500/20 bg-yellow-500/5">
      <CardContent className="p-4">
        <div className="flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 text-yellow-400 mt-0.5 shrink-0" aria-hidden="true" />
          <div>
            <p className="font-medium text-sm">{count.toLocaleString()} document{count > 1 ? 's' : ''} never retrieved by RAG</p>
            <p className="text-sm text-muted-foreground mt-1">
              These documents exist in your knowledge base but have never been used in any RAG query.
              Consider adding better tags, keywords, or descriptions to help the AI find and use them.
            </p>
          </div>
        </div>
      </CardContent>
    </Card>
  )
}

/** The Documents tab: the figures, the documents, then how they were searched (PRD-315 6.3). */
export function AnalyticsDocuments({ days }: Props) {
  const { data, isLoading, refetch } = useDocumentAnalyticsUnified(days)
  const retry = () => { void refetch() }
  if (isLoading) return <DocumentsLoading />
  if (!data) return <FiguresFailed what="Document figures" onRetry={retry} />
  const { figures, failed } = data
  return (
    <div className="space-y-6">
      <SomeFiguresFailed show={data.someFailed} onRetry={retry} />
      <div className="space-y-2">
        <StatsBar stats={documentStats(data, days)} />
        <DocumentsNote agentOutputs={figures.agentOutputs} />
      </div>
      <NeverRead count={data.neverAccessed} />
      <DocumentsTable documents={data.documents} total={failed.totals ? undefined : figures.total} failed={failed.documents} />
      {data.usage && <DocumentSearches usage={data.usage} />}
    </div>
  )
}

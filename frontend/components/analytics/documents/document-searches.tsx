'use client'

import { Database } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import type { useDocumentAnalyticsUnified } from '@/hooks/use-unified-analytics'

type DocumentUsage = NonNullable<NonNullable<ReturnType<typeof useDocumentAnalyticsUnified>['data']>['usage']>

const TERMS_SHOWN = 8

function SearchFigure({ count, label }: { readonly count: number | undefined; readonly label: string }) {
  return (
    <div className="rounded-lg bg-secondary/20 p-3 text-center">
      <p className="text-2xl font-bold">{count ?? 0}</p>
      <p className="text-sm text-muted-foreground">{label}</p>
    </div>
  )
}

function TopTerms({ terms }: { readonly terms: NonNullable<DocumentUsage['popular_search_terms']> }) {
  if (terms.length === 0) return null
  return (
    <div className="mt-4">
      <p className="mb-2 text-sm font-medium">Top Search Terms</p>
      <div className="flex flex-wrap gap-2">
        {terms.slice(0, TERMS_SHOWN).map((term, index) => (
          <Badge key={index} variant="secondary" className="text-xs [overflow-wrap:anywhere]">
            {term.query || term.term} ({term.count || term.frequency})
          </Badge>
        ))}
      </div>
    </div>
  )
}

/** How the documents were searched in the period, under the documents themselves. */
export function DocumentSearches({ usage }: { readonly usage: DocumentUsage }) {
  return (
    <Card className="glass-card">
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Database className="h-5 w-5 text-purple-400" aria-hidden="true" />
          RAG Performance
        </CardTitle>
      </CardHeader>
      <CardContent>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <SearchFigure count={usage.total_events} label="Total Events" />
          <SearchFigure count={usage.event_counts?.rag_query} label="RAG Queries" />
          <SearchFigure count={usage.event_counts?.document_searched} label="Document Searches" />
        </div>
        <TopTerms terms={usage.popular_search_terms ?? []} />
      </CardContent>
    </Card>
  )
}

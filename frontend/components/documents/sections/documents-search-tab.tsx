'use client'

import { ExternalLink, FileText } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import type { SearchResult } from '@/hooks/use-semantic-search-api'

import { SemanticSearch } from '../semantic-search'

import { SearchTools } from './search-tools'

interface DocumentsSearchTabProps {
  /** The result picked in the list, kept by the section so it survives a move between its tabs. */
  readonly selected: SearchResult | null
  readonly onSelect: (result: SearchResult) => void
  readonly onOpenDocument: (documentId: number) => void
}

/** Semantic search beside the picked result. Moved from document-management.tsx. */
function SearchAndResult({ selected, onSelect, onOpenDocument }: DocumentsSearchTabProps) {
  return (
    <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
      <div className="lg:col-span-2">
        <SemanticSearch
          context="documents"
          onResultSelect={onSelect}
          standalone={true}
          showActions={true}
          maxResults={20}
        />
      </div>
      <div className="lg:col-span-1">
        {selected ? (
          <Card className="glass-card sticky top-6">
            <CardHeader>
              <div className="flex items-center gap-2">
                <FileText className="w-5 h-5 text-info" />
                <CardTitle className="text-base truncate">
                  {selected.source?.filename || 'Document'}
                </CardTitle>
              </div>
              <div className="flex items-center gap-2 mt-2">
                <Badge className="text-success bg-success/10 border-success/20">
                  {(selected.similarity * 100).toFixed(0)}% Match
                </Badge>
                {selected.source?.file_type && (
                  <Badge variant="outline">
                    {selected.source.file_type.toUpperCase()}
                  </Badge>
                )}
              </div>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="bg-muted/30 rounded-lg p-4 max-h-96 overflow-y-auto">
                <p className="text-sm whitespace-pre-wrap">
                  {selected.preview || selected.excerpt || ''}
                </p>
              </div>
              <div className="space-y-2 text-xs text-muted-foreground">
                {selected.chunk_count && (
                  <div>{selected.chunk_count} chunks in document</div>
                )}
                {selected.source?.file_size != null && (
                  <div>{(selected.source.file_size / 1024).toFixed(1)} KB</div>
                )}
                {selected.source?.upload_date && (
                  <div>Uploaded: {new Date(selected.source.upload_date).toLocaleDateString()}</div>
                )}
              </div>
              <div className="flex gap-2">
                {selected.document_id && (
                  <Button
                    size="sm"
                    variant="outline"
                    onClick={() => onOpenDocument(selected.document_id!)}
                  >
                    <ExternalLink className="w-3 h-3 mr-1" />
                    Open Document
                  </Button>
                )}
              </div>
            </CardContent>
          </Card>
        ) : (
          <Card className="glass-card">
            <CardContent className="p-12 text-center">
              <FileText className="w-12 h-12 mx-auto text-muted-foreground mb-3" />
              <p className="text-sm text-muted-foreground">
                Select a search result to view details
              </p>
            </CardContent>
          </Card>
        )}
      </div>
    </div>
  )
}

/** The Search tab: the search, and under it the tools that look at the documents another way (PRD-315 4.12). */
export function DocumentsSearchTab(props: DocumentsSearchTabProps) {
  return (
    <>
      <SearchAndResult {...props} />
      <SearchTools />
    </>
  )
}

'use client'

import { useMemo } from 'react'
import { Brain, Database, FileText, Image, Search, Upload } from 'lucide-react'

import { RAGContextBuilder } from '@/components/context/rag-context-builder'
import { MultimodalKnowledgePanel } from '@/components/knowledge/MultimodalKnowledgePanel'
import { FilterTabs, TabsContent, type FilterTab } from '@/components/shared/filter-tabs'
import type { SearchResult } from '@/hooks/use-semantic-search-api'

import { DocumentProcessing } from '../document-processing'

import type { OpenedProvider } from './document-provider-view'
import { unfinishedCount } from './document-status'
import { DocumentsLibraryTab } from './documents-library-tab'
import { DocumentsSearchTab } from './documents-search-tab'
import { DocumentsUploadTab } from './documents-upload-tab'
import type { BackendDocument } from './types'
import type { DocumentActions } from './use-document-actions'

/** The tab whose label carries the count of unfinished documents (PRD-291 §4.11). */
const PROCESSING_TAB = 'processing'

/** The Documents section's own six tabs (PRD-244: one shared, style-aware strip). Not addresses (PRD-291 §4.10). */
const DOCUMENT_TABS: readonly FilterTab[] = [
  { value: 'library', label: 'Library', icon: FileText },
  { value: PROCESSING_TAB, label: 'Processing', icon: Database },
  { value: 'multimodal', label: 'Multimodal', icon: Image },
  { value: 'search', label: 'Search', icon: Search },
  { value: 'rag', label: 'RAG Test', icon: Brain },
  { value: 'upload', label: 'Upload', icon: Upload },
]

export const DEFAULT_DOCUMENT_TAB = 'library'

/** The six tabs' ids, which a kept tab is checked against (use-kept-choice.ts). */
export const DOCUMENT_TAB_IDS: readonly string[] = DOCUMENT_TABS.map((tab) => tab.value)

/**
 * The six tabs with the Processing tab's count: the documents that are not finished, being processed or failed
 * (document-status.ts). The count is one number, drawn as the tab strip draws any count in each style.
 */
function documentTabsWithCount(unfinished: number): FilterTab[] {
  return DOCUMENT_TABS.map((tab) => (tab.value === PROCESSING_TAB ? { ...tab, count: unfinished } : tab))
}

interface DocumentTabsProps {
  readonly tab: string
  readonly onTabChange: (tab: string) => void
  readonly documents: BackendDocument[]
  readonly actions: DocumentActions
  readonly searchResult: SearchResult | null
  readonly onSearchResult: (result: SearchResult) => void
  readonly onOpenProvider: (provider: OpenedProvider) => void
  readonly uploading: boolean
  readonly onDropFiles: (files: FileList) => void
  readonly onOpenUpload: () => void
  readonly canEdit: boolean
  readonly onRefreshDocuments?: () => Promise<unknown>
}

/** Library, Processing (with its count), Multimodal, Search, RAG Test and Upload, held in the section's state as before. */
export function DocumentTabs(props: DocumentTabsProps) {
  const { documents, actions } = props
  const tabs = useMemo(() => documentTabsWithCount(unfinishedCount(documents)), [documents])
  return (
    <FilterTabs tabs={tabs} value={props.tab} onValueChange={props.onTabChange}>
      <TabsContent value="library" className="space-y-6">
        <DocumentsLibraryTab documents={documents} onOpenProvider={props.onOpenProvider} />
      </TabsContent>

      <TabsContent value="processing" className="space-y-6">
        <DocumentProcessing
          documents={documents}
          onRefreshDocuments={props.onRefreshDocuments}
          onDocumentSelect={(docId) => {
            const doc = documents.find((d) => d.id === parseInt(docId))
            if (doc) actions.showDetails(doc.id)
          }}
        />
      </TabsContent>

      <TabsContent value="multimodal" className="space-y-6">
        <MultimodalKnowledgePanel />
      </TabsContent>

      <TabsContent value="search" className="space-y-6">
        <DocumentsSearchTab selected={props.searchResult} onSelect={props.onSearchResult} onOpenDocument={actions.showDetails} />
      </TabsContent>

      <TabsContent value="rag" className="space-y-6">
        <RAGContextBuilder />
      </TabsContent>

      <TabsContent value="upload" className="space-y-6">
        <DocumentsUploadTab uploading={props.uploading} onDropFiles={props.onDropFiles} onOpenUpload={props.onOpenUpload} canEdit={props.canEdit} />
      </TabsContent>
    </FilterTabs>
  )
}

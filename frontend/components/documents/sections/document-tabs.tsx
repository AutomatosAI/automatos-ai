'use client'

import { useMemo } from 'react'
import { Database, FileText, Search } from 'lucide-react'

import { FilterTabs, TabsContent, type FilterTab } from '@/components/shared/filter-tabs'
import { useDocumentTotals } from '@/hooks/use-document-lists'
import type { SearchResult } from '@/hooks/use-semantic-search-api'

import { DocumentProcessing } from '../document-processing'
import type { StorageChoice } from '../library/storage-sources'
import { failedLabel } from '../processing/processing-copy'

import { documentCounts, type DocumentCounts } from './document-status'
import { DocumentsLibraryTab } from './documents-library-tab'
import { DocumentsSearchTab } from './documents-search-tab'
import type { BackendDocument } from './types'
import type { DocumentActions } from './use-document-actions'

/** The tab whose label carries the count of unfinished documents (PRD-291 §4.11). */
const PROCESSING_TAB = 'processing'

/**
 * The Documents section's own three tabs (PRD-244: one shared, style-aware strip; PRD-315 4.12: the page's only row
 * of tabs). Not addresses (PRD-291 §4.10). Upload is the button in the page's head.
 */
const DOCUMENT_TABS: readonly FilterTab[] = [
  { value: 'library', label: 'Library', icon: FileText },
  { value: 'search', label: 'Search', icon: Search },
  { value: PROCESSING_TAB, label: 'Processing', icon: Database },
]

export const DEFAULT_DOCUMENT_TAB = 'library'

/** The three tabs' ids, which a kept tab is checked against (use-kept-choice.ts). */
export const DOCUMENT_TAB_IDS: readonly string[] = DOCUMENT_TABS.map((tab) => tab.value)

/**
 * PRD-315 2.16 — the Processing tab's label, which says what the tab opens on. With failures: "Processing: 12 failed".
 * Without: the number still on their way in, drawn as the tab strip draws any count in each style; and none until the
 * server has counted. The failed label has no icon, because Classic hides a label behind its icon on a phone.
 */
function processingTab(tab: FilterTab, counts: DocumentCounts | null): FilterTab {
  if (counts === null) return tab
  if (counts.failed.count > 0) return { value: tab.value, label: `${tab.label}: ${failedLabel(counts.failed.count)}` }
  return { ...tab, count: counts.waiting.count + counts.processing.count }
}

interface DocumentTabsProps {
  readonly tab: string
  readonly onTabChange: (tab: string) => void
  /** The first page of the documents under the page's team filter. */
  readonly documents: readonly BackendDocument[]
  /** The page's team filter, or null for all teams. */
  readonly team: string | null
  readonly actions: DocumentActions
  readonly searchResult: SearchResult | null
  readonly onSearchResult: (result: SearchResult) => void
  /** Where the documents the Library shows are stored. */
  readonly storage: StorageChoice
  readonly onStorageChange: (storage: StorageChoice) => void
  readonly onOpenUpload: () => void
  readonly canEdit: boolean
  readonly onRefreshDocuments?: () => Promise<unknown>
}

/** Library, Search and Processing (with its count), held in the section's state. */
export function DocumentTabs(props: DocumentTabsProps) {
  const { team, actions } = props
  const { data: totals } = useDocumentTotals(team)
  const tabs = useMemo(() => {
    const counts = totals === undefined ? null : documentCounts(totals.statuses)
    return DOCUMENT_TABS.map((tab) => (tab.value === PROCESSING_TAB ? processingTab(tab, counts) : tab))
  }, [totals])
  return (
    <FilterTabs tabs={tabs} value={props.tab} onValueChange={props.onTabChange}>
      <TabsContent value="library" className="space-y-6">
        <DocumentsLibraryTab
          documents={props.documents}
          team={team}
          storage={props.storage}
          onStorageChange={props.onStorageChange}
          actions={actions}
          onOpenUpload={props.onOpenUpload}
          canEdit={props.canEdit}
        />
      </TabsContent>

      <TabsContent value="search" className="space-y-6">
        <DocumentsSearchTab selected={props.searchResult} onSelect={props.onSearchResult} onOpenDocument={actions.showDetails} />
      </TabsContent>

      <TabsContent value="processing" className="space-y-6">
        <DocumentProcessing
          team={team}
          onRefreshDocuments={props.onRefreshDocuments}
          onDocumentSelect={actions.showDetails}
          onOpenUpload={props.onOpenUpload}
          canEdit={props.canEdit}
        />
      </TabsContent>
    </FilterTabs>
  )
}

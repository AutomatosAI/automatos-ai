'use client'

/**
 * PRD-288 §11.7: a module's described page, at /m/<namespace>/<slug>/<path> when the row names a
 * described page at that path (components/modules/module-page-host.tsx decides).
 *
 * - The caller may not use the module: why, exactly as the host's own page says it (CannotUse). Nothing
 *   is fetched.
 * - Otherwise it reads the page (`GET …/pages/{page_id}`) and the module's records answer (`GET …/records`),
 *   draws lane E's change bar (what a manager may do with the page, and what waits), then the page itself inside
 *   the core's page boundary: a component that throws draws the page error in its own place, and the header and
 *   the shell stay.
 * - Since PRD-300 Wave 2 (US-221) the page is one A2UI message, drawn by the same renderer as the dashboards
 *   (./module-page-surface.tsx), in the browser only; what its buttons raise, the page's host acts on.
 * - A page answer the browser cannot read is refused whole with one sentence: half a page is never drawn.
 *
 * The record the address names is `?record=<id>`, read with useSearchParams inside Suspense. It renders
 * inside MainLayout, so it wears whichever theme is active; it adds no theme slot. All server data comes
 * through react-query; nothing is read from the browser's own storage.
 */
import { useSearchParams } from 'next/navigation'
import { Suspense, useMemo } from 'react'

import { PageChangeBar } from '@/components/described-pages/edit/page-change-bar'
import { CannotUse } from '@/components/modules/module-plain-page'
import { ErrorState, LoadingState, PageHeader } from '@/components/shared'
import { PageBoundary } from '@/components/theme-host/page-boundary'
import { useModulePage } from '@/hooks/use-module-page'
import { useModuleRecordTypes } from '@/hooks/use-module-records'
import { pagesById, recordIdOf } from '@/lib/described-pages/address'
import { DOCUMENT_REFUSED, LOADING_DESCRIBED_PAGE } from '@/lib/described-pages/labels'
import type { PageMessage } from '@/lib/dashboards/types'
import { isRefusedDocument } from '@/lib/described-pages/requests'
import type { RecordsAnswer } from '@/lib/described-pages/types'
import type { ModulePartPage, ModuleRow } from '@/lib/modules/types'
import { themeErrorMessage } from '@/lib/theme-host/api'

import { ModulePageSurface } from './module-page-surface'
import { DescribedPageProvider, type DescribedPageScope } from './scope'

interface DocumentProps {
  readonly row: ModuleRow
  readonly pageId: string
  readonly document: PageMessage
  readonly records: RecordsAnswer | null
}

/** The page's message, with the record the address names. */
function AddressedDocument({ row, pageId, document, records }: DocumentProps) {
  const recordId = recordIdOf(useSearchParams())
  const scope = useMemo<DescribedPageScope>(
    () => ({
      moduleId: row.id,
      pageId,
      row,
      records,
      pages: pagesById(row),
      recordId,
    }),
    [row, pageId, records, recordId],
  )
  return (
    <DescribedPageProvider scope={scope}>
      <ModulePageSurface message={document} />
    </DescribedPageProvider>
  )
}

function DocumentArea({ row, page, document }: { row: ModuleRow; page: ModulePartPage; document: PageMessage }) {
  const records = useModuleRecordTypes(row.id)
  if (records.isLoading) return <LoadingState variant="page" label={LOADING_DESCRIBED_PAGE} />
  return (
    <>
      {records.isError && <ErrorState description={themeErrorMessage(records.error)} onRetry={() => void records.refetch()} />}
      <PageBoundary key={`${row.id}/${page.id}`}>
        <Suspense fallback={<LoadingState variant="page" label={LOADING_DESCRIBED_PAGE} />}>
          <AddressedDocument row={row} pageId={page.id} document={document} records={records.data ?? null} />
        </Suspense>
      </PageBoundary>
    </>
  )
}

function DescribedPageBody({ row, page }: { row: ModuleRow; page: ModulePartPage }) {
  const answer = useModulePage(row.id, page.id)
  const records = useModuleRecordTypes(row.id)
  if (answer.isLoading) return <LoadingState variant="page" label={LOADING_DESCRIBED_PAGE} />
  if (isRefusedDocument(answer.error)) {
    return (
      <p className="text-sm text-muted-foreground" data-testid="described-page-refused">
        {DOCUMENT_REFUSED}
      </p>
    )
  }
  if (answer.isError || answer.data === undefined) {
    return <ErrorState description={themeErrorMessage(answer.error)} onRetry={() => void answer.refetch()} />
  }
  return (
    <>
      <PageChangeBar moduleId={row.id} answer={answer.data} records={records.data} />
      <DocumentArea row={row} page={page} document={answer.data.document} />
    </>
  )
}

export function DescribedPage({ row, page }: { row: ModuleRow; page: ModulePartPage }) {
  return (
    <div className="space-y-6" data-testid="described-page">
      <PageHeader eyebrow={row.name} title={page.label} titleAccent="" />
      {row.visible ? <DescribedPageBody row={row} page={page} /> : <CannotUse row={row} />}
    </div>
  )
}

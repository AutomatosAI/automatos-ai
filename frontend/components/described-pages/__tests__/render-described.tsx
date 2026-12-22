/**
 * PRD-288 §11.7: draws a described page for the tests: the page answer around a page message and the records
 * answer, served by the test file's mocked apiClient, then DescribedPage under a fresh query client. Each
 * test file mocks the modules itself (see described-page.test.tsx), so every mock returns the same object
 * on every call; a file that draws the page mocks `next/dynamic` to hand over the live surface at once.
 */
import type { Mock } from 'vitest'

import { DescribedPage } from '@/components/described-pages/described-page'
import { renderWithQuery } from '@/components/settings/modules/__tests__/modules-fixtures'
import {
  DESCRIBED_PAGES,
  RECORDS,
  pageAnswer,
  rowWithDescribedPages,
} from '@/lib/described-pages/__tests__/page-fixtures'
import type { PageMessage } from '@/lib/dashboards/types'
import type { RecordsAnswer } from '@/lib/described-pages/types'
import type { ModuleRow } from '@/lib/modules/types'

/** The apiClient methods every described page test serves. */
export interface DescribedApi {
  readonly getModulePage: Mock
  readonly getModuleRecordTypes: Mock
}

export interface DescribedOptions {
  readonly pageId?: string
  readonly records?: RecordsAnswer
  readonly row?: ModuleRow
  /** False leaves `getModulePage` as the test set it (a pending read, a refusal). */
  readonly servePage?: boolean
}

export function renderDescribed(api: DescribedApi, document: PageMessage, options: DescribedOptions = {}) {
  const pageId = options.pageId ?? 'incidents'
  const page = DESCRIBED_PAGES.find((candidate) => candidate.id === pageId) ?? DESCRIBED_PAGES[0]
  if (options.servePage !== false) api.getModulePage.mockResolvedValue(pageAnswer(document, page.id))
  api.getModuleRecordTypes.mockResolvedValue(options.records ?? RECORDS)
  return renderWithQuery(<DescribedPage row={options.row ?? rowWithDescribedPages()} page={page} />)
}

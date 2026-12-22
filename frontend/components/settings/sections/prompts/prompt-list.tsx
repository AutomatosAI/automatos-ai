'use client'

/**
 * PRD-294 §4.8 (US-206) — the list shape of Settings → Prompts: every stored prompt with what it does, its live
 * version, a draft mark and the draft's last test; a search box and a category filter. The section's first read
 * (no filter) is the frame's; a filtered read that fails says so here with Retry and never shows an empty list. A
 * long list shows its first prompts, then Show more (PRD-315 1.16).
 */
import { useState } from 'react'

import { SettingsCard } from '@/components/settings/parts/settings-card'
import { ShowMore, useFirstRows } from '@/components/settings/parts/show-more'

import { FILTERED_FAILED, LIST_LINE, LIST_TITLE, NO_MATCH, NO_PROMPTS } from './copy'
import { PromptFiltersBar } from './prompt-filters'
import { PromptListRow } from './prompt-list-row'
import { NO_FILTERS, usePromptCategories, usePromptList, type PromptFilters } from './prompt-queries'
import { FailedLine, QuietLine } from './status-lines'

function isFiltered(filters: PromptFilters): boolean {
  return filters.category !== null || filters.search.trim() !== ''
}

export function PromptList() {
  const [filters, setFilters] = useState<PromptFilters>(NO_FILTERS)
  const list = usePromptList(filters)
  const categories = usePromptCategories()
  const rows = list.data ?? []
  const first = useFirstRows(rows)
  const failed = list.isError && !list.isFetching
  return (
    <SettingsCard alwaysOpen title={LIST_TITLE} description={LIST_LINE} testId="prompts-list">
      <PromptFiltersBar filters={filters} categories={categories.data ?? []} onChange={setFilters} />
      {failed && <FailedLine text={FILTERED_FAILED} onRetry={() => { void list.refetch() }} testId="prompts-filter-failed" />}
      {!failed && rows.length === 0 && (
        <QuietLine text={isFiltered(filters) ? NO_MATCH : NO_PROMPTS} testId="prompts-empty" />
      )}
      {!failed && (
        <ul className="m-0 flex list-none flex-col divide-y divide-border/60 p-0" aria-label={LIST_TITLE}>
          {first.shown.map((prompt) => <PromptListRow key={prompt.id} prompt={prompt} />)}
        </ul>
      )}
      {!failed && <ShowMore list={first} testId="prompts-more" />}
    </SettingsCard>
  )
}

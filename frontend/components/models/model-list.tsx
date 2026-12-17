'use client'

/**
 * PRD-287 §4.4 — the list, top to bottom: search, filters, a count, the models grouped by provider,
 * "Show more" while the server has more, and the footer. The arrow keys walk the rows.
 */
import { useEffect, useRef, type KeyboardEvent as ReactKeyboardEvent } from 'react'
import { Loader2 } from 'lucide-react'

import { ErrorState } from '@/components/shared/error-state'
import { LoadingState } from '@/components/shared/loading-state'
import { SearchInput } from '@/components/shared/search-input'
import { Button } from '@/components/ui/button'
import { BrowserFooter } from './browser-footer'
import { CATALOG_PAGE_SIZE } from './catalog-query'
import { CatalogFiltersBar } from './catalog-filters'
import type { ModelGroup } from './group-models'
import { LOADING_MODELS, MODELS_FAILED, NO_MODELS, SEARCH_MODELS, WHO_PAYS_LABELS, modelCount, showMore } from './model-copy'
import { moveRowFocus } from './pick-mode'
import type { PickMode } from './pick-mode'
import { ProviderGroupSection } from './provider-group'
import type { KeyPermission } from './use-key-permission'
import type { ModelBrowser } from './use-model-browser'

export interface ModelListProps {
  browser: ModelBrowser
  mode: PickMode
  permission: KeyPermission
}

/** The ways the callable providers are paid, each a word the server accepts as a filter. */
function payingWords(browser: ModelBrowser): string[] {
  const words = (browser.catalog.groups ?? [])
    .filter((group) => group.callable && group.who_pays && group.who_pays in WHO_PAYS_LABELS)
    .map((group) => group.who_pays as string)
  return Array.from(new Set(words))
}

function MoreButton({ browser }: { browser: ModelBrowser }) {
  const { catalog } = browser
  if (!catalog.hasMore) return null
  const remaining = Math.min(CATALOG_PAGE_SIZE, catalog.total - catalog.models.length)
  return (
    <Button type="button" variant="outline" size="sm" className="w-full rounded-full" onClick={catalog.loadMore} disabled={catalog.loadingMore}>
      {catalog.loadingMore && <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" />}
      {showMore(remaining)}
    </Button>
  )
}

function Groups({ browser, mode, permission }: ModelListProps) {
  const { catalog } = browser
  const groupsRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const el = groupsRef.current
    if (!el) return
    const onKeyDown = (event: KeyboardEvent) => {
      moveRowFocus({
        key: event.key,
        currentTarget: el,
        preventDefault: () => event.preventDefault(),
      } as unknown as ReactKeyboardEvent<HTMLElement>)
    }
    el.addEventListener('keydown', onKeyDown)
    return () => el.removeEventListener('keydown', onKeyDown)
  }, [browser.groups.length, catalog.loading, catalog.failed])
  if (catalog.loading) return <LoadingState variant="inline" label={LOADING_MODELS} />
  if (catalog.failed) return <ErrorState description={MODELS_FAILED} onRetry={catalog.retry} className="py-6" />
  if (browser.groups.length === 0) return <p className="py-4 text-sm text-muted-foreground" data-testid="no-models">{NO_MODELS}</p>
  return (
    <div ref={groupsRef} className="space-y-4" data-testid="model-groups">
      {browser.groups.map((group: ModelGroup) => (
        <ProviderGroupSection
          key={group.provider}
          group={group}
          open={browser.isOpen(group)}
          onToggle={browser.toggleGroup}
          permission={permission}
          onAddKey={browser.showKeyForm}
          mode={mode}
          onDetails={browser.showDetails}
          onLoadMore={catalog.hasMore && !catalog.loadingMore ? catalog.loadMore : null}
        />
      ))}
    </div>
  )
}

export function ModelList({ browser, mode, permission }: ModelListProps) {
  const { catalog } = browser
  return (
    <div className="space-y-4">
      <SearchInput value={browser.search} onChange={browser.setSearch} placeholder={SEARCH_MODELS} ariaLabel={SEARCH_MODELS} />
      <CatalogFiltersBar filters={browser.filters} onChange={browser.setFilters} whoPays={payingWords(browser)} />
      <p className="text-xs text-muted-foreground" aria-live="polite" data-testid="model-count">
        {catalog.loading ? LOADING_MODELS : modelCount(catalog.models.length, catalog.total)}
      </p>
      <Groups browser={browser} mode={mode} permission={permission} />
      <MoreButton browser={browser} />
      <BrowserFooter
        purpose={browser.purpose}
        includeNoTools={browser.includeNoTools}
        onIncludeNoTools={browser.setIncludeNoTools}
        locked={catalog.locked}
        limited={catalog.limited}
      />
    </div>
  )
}

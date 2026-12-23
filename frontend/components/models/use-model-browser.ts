'use client'

/**
 * PRD-287 §4.4 — the state of the model list, shared by the popup and the several-at-once form:
 * the search (debounced, then sent to the server), the filters, "Show models without tool
 * calling", which provider groups are open, and what the list shows now (the list, a model's
 * details, or the key form for a closed provider).
 */
import { useCallback, useMemo, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'

import { useDebouncedValue } from '@/components/workspace/gallery-view/use-debounced-value'
import { MODEL_CATALOG_KEY } from './catalog-query'
import { groupModels } from './group-models'
import type { ModelGroup } from './group-models'
import { NO_FILTERS, hasFilters } from './model-types'
import type { CatalogFilters, CatalogModel, ModelPurpose } from './model-types'
import { useModelCatalog } from './use-model-catalog'
import type { ModelCatalog } from './use-model-catalog'

export const SEARCH_DEBOUNCE_MS = 300

export type BrowserView =
  | { kind: 'list' }
  | { kind: 'details'; model: CatalogModel }
  | { kind: 'key'; group: ModelGroup }

export interface BrowserQuery {
  purpose: ModelPurpose
  /** The text as typed. */
  search: string
  setSearch: (value: string) => void
  filters: CatalogFilters
  setFilters: (filters: CatalogFilters) => void
  includeNoTools: boolean
  setIncludeNoTools: (value: boolean) => void
  catalog: ModelCatalog
  groups: readonly ModelGroup[]
}

export interface BrowserNavigation {
  view: BrowserView
  isOpen: (group: ModelGroup) => boolean
  toggleGroup: (group: ModelGroup) => void
  showDetails: (model: CatalogModel) => void
  showKeyForm: (group: ModelGroup) => void
  showList: () => void
  /** A key was saved for `provider` and did not fail: refresh every read, open its group. */
  keySaved: (provider: string) => void
}

export type ModelBrowser = BrowserQuery & BrowserNavigation

function useBrowserQuery(purpose: ModelPurpose, enabled: boolean): BrowserQuery {
  const [search, setSearch] = useState('')
  const [filters, setFilters] = useState<CatalogFilters>(NO_FILTERS)
  const [includeNoTools, setIncludeNoTools] = useState(false)
  const term = useDebouncedValue(search.trim(), SEARCH_DEBOUNCE_MS)
  const catalog = useModelCatalog({ purpose, search: term, filters, includeNoTools, enabled })
  const narrowed = term.length > 0 || hasFilters(filters)
  const groups = useMemo(
    () => groupModels(catalog.models, catalog.groups, narrowed),
    [catalog.models, catalog.groups, narrowed],
  )
  return { purpose, search, setSearch, filters, setFilters, includeNoTools, setIncludeNoTools, catalog, groups }
}

function useBrowserNavigation(): BrowserNavigation {
  const queryClient = useQueryClient()
  const [view, setView] = useState<BrowserView>({ kind: 'list' })
  const [opened, setOpened] = useState<Readonly<Record<string, boolean>>>({})
  const isOpen = useCallback((group: ModelGroup) => opened[group.provider] ?? group.callable, [opened])
  const toggleGroup = useCallback((group: ModelGroup) => {
    setOpened((now) => ({ ...now, [group.provider]: !(now[group.provider] ?? group.callable) }))
  }, [])
  const keySaved = useCallback((provider: string) => {
    void queryClient.invalidateQueries({ queryKey: [...MODEL_CATALOG_KEY] })
    setOpened((now) => ({ ...now, [provider]: true }))
    setView({ kind: 'list' })
  }, [queryClient])
  return {
    view,
    isOpen,
    toggleGroup,
    showDetails: (model) => setView({ kind: 'details', model }),
    showKeyForm: (group) => setView({ kind: 'key', group }),
    showList: () => setView({ kind: 'list' }),
    keySaved,
  }
}

export function useModelBrowser(purpose: ModelPurpose, enabled: boolean): ModelBrowser {
  return { ...useBrowserQuery(purpose, enabled), ...useBrowserNavigation() }
}

/**
 * PRD-300 §5.14 (US-208) — core's catalogue as the library's `Catalog`: core's id, protocol 1.0, the React
 * implementations given, and no functions, so a page that calls one is refused and nothing in a page runs.
 *
 * The implementations are the next builder's (`lib/a2ui/implementations.tsx`): one for each API of ./apis.ts,
 * written with `createComponentImplementation(StatApi, ({props, buildChild}) => …)` from `@a2ui/react`.
 */
import { Catalog } from '@a2ui/web_core'
import type { ReactCatalogComponent } from '@a2ui/react'

import { PAGES_CATALOG_ID, PAGES_PROTOCOL_VERSION } from './catalog-id'

const NO_FUNCTIONS: readonly never[] = []

export type PagesCatalog = Catalog<ReactCatalogComponent>

/** The library's catalog of core's pages, drawing each component with the implementation of its name. */
export function pagesCatalog(implementations: readonly ReactCatalogComponent[]): PagesCatalog {
  return new Catalog<ReactCatalogComponent>(PAGES_CATALOG_ID, PAGES_PROTOCOL_VERSION, implementations, NO_FUNCTIONS)
}

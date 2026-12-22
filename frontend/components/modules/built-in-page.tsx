'use client'

/**
 * PRD-288 §10.4 (US-203) — a module's built-in page, at /m/<namespace>/<slug>/<path> when the row
 * names a built-in page at that path (components/modules/module-page-host.tsx decides).
 *
 * - The caller may use the module (`visible`) and this build ships a screen for
 *   `<module id>/<page id>` (lib/modules/built-in-pages.ts): the screen, loaded lazily inside
 *   Suspense, under the shell's own page header.
 * - The caller may not use the module: why, exactly as the host's own page says it (CannotUse).
 *   The screen is never loaded.
 * - The manifest names the page but this build ships no screen for it: one plain sentence.
 *
 * A screen that throws while it renders draws the core's page error (PageBoundary, the boundary a
 * theme's frame puts round every page) in its own place: the header and the shell stay.
 *
 * It renders inside MainLayout, so it wears whichever theme is active; it adds no theme slot. The
 * registry is a constant and the row comes through react-query, so nothing here updates React
 * urgently at page load from anything kept in the browser.
 */
import { Suspense, lazy, type ComponentType, type LazyExoticComponent } from 'react'

import { LoadingState, PageHeader } from '@/components/shared'
import { PageBoundary } from '@/components/theme-host/page-boundary'
import { builtInPageKey, type BuiltInScreenLoader } from '@/lib/modules/built-in-page-map'
import { builtInScreen } from '@/lib/modules/built-in-pages'
import { LOADING_PAGE, PAGE_NOT_IN_BUILD } from '@/lib/modules/labels'
import type { ModulePartPage, ModuleRow } from '@/lib/modules/types'

import { CannotUse } from './module-plain-page'

type LazyScreen = LazyExoticComponent<ComponentType>

/**
 * One lazy component for each screen, made the first time it is drawn and kept: a lazy component
 * made again on a later render would be a new component, drawn from scratch each time.
 */
const LAZY_SCREENS = new WeakMap<BuiltInScreenLoader, LazyScreen>()

/**
 * A rejected lazy component stays rejected (React caches it), so a screen whose code failed to load
 * (an old tab after a deploy) could never be drawn again. The loader the lazy is made from drops its
 * entry when the load fails, so the next draw makes a fresh lazy and imports again.
 */
export function lazyScreen(load: BuiltInScreenLoader): LazyScreen {
  const known = LAZY_SCREENS.get(load)
  if (known !== undefined) return known
  const made: LazyScreen = lazy(() =>
    load().catch((error: unknown) => {
      if (LAZY_SCREENS.get(load) === made) LAZY_SCREENS.delete(load)
      throw error
    }),
  )
  LAZY_SCREENS.set(load, made)
  return made
}

/** The lazy is looked up here, inside the boundary, so "Try again" draws this again and finds a fresh one. */
function ScreenBody({ load }: { load: BuiltInScreenLoader }) {
  const Screen = lazyScreen(load)
  return (
    <Suspense fallback={<LoadingState variant="page" label={LOADING_PAGE} />}>
      <Screen />
    </Suspense>
  )
}

function BuiltInScreen({ load }: { load: BuiltInScreenLoader }) {
  return (
    <PageBoundary>
      <ScreenBody load={load} />
    </PageBoundary>
  )
}

function BuiltInPageBody({ row, page }: { row: ModuleRow; page: ModulePartPage }) {
  if (!row.visible) return <CannotUse row={row} />
  const load = builtInScreen(row.id, page.id)
  if (load === null) {
    return (
      <p className="text-sm text-muted-foreground" data-testid="module-page-not-in-build">
        {PAGE_NOT_IN_BUILD}
      </p>
    )
  }
  // Keyed by the page, so moving to another page starts its boundary afresh.
  return <BuiltInScreen key={builtInPageKey(row.id, page.id)} load={load} />
}

export function BuiltInPage({ row, page }: { row: ModuleRow; page: ModulePartPage }) {
  return (
    <div className="space-y-6">
      <PageHeader eyebrow={row.name} title={page.label} titleAccent="" />
      <BuiltInPageBody row={row} page={page} />
    </div>
  )
}

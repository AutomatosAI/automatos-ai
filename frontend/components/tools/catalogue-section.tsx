'use client'

/**
 * PRD-286 Wave 2 — All apps: the catalogue without the workspace's connected apps
 * (`exclude_connected=true`), 60 at a time in the server's order (most actions first). The next 60
 * load when the line under the grid scrolls into view. The category pills are the top 15 by count.
 */
import { useEffect, useRef } from 'react'
import { Loader2 } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import type { ViewMode } from '@/hooks/use-view-mode'
import { AppGrid, SectionHeading } from './app-grid'
import type { AppView } from './app-view'
import type { ConnectProps } from './app-sections'
import { CatalogueCard } from './catalogue-card'
import { ALL_APPS_TITLE, ALL_CATEGORIES, LOAD_MORE, NO_CATALOGUE_MATCH } from './copy'
import type { CategoryOption } from './use-tools-page'

/** Start loading the next page this far before the line is on screen. */
const SENTINEL_MARGIN = '400px'

interface CategoryPillsProps {
  readonly categories: readonly CategoryOption[]
  readonly selected: string | null
  readonly onSelect: (category: string | null) => void
}

function Pill({ name, count, on, onClick }: { name: string; count?: number; on: boolean; onClick: () => void }) {
  return (
    <Button
      variant={on ? 'default' : 'outline'}
      size="sm"
      aria-pressed={on}
      onClick={onClick}
      className={`whitespace-nowrap flex-shrink-0 ${on ? 'bg-secondary border-primary/50 text-foreground font-semibold' : 'border-secondary text-muted-foreground hover:bg-secondary'}`}
    >
      {name}
      {typeof count === 'number' && count > 0 && (
        <Badge variant="secondary" className="ml-2 bg-secondary/50 text-xs">{count}</Badge>
      )}
    </Button>
  )
}

export function CategoryPills({ categories, selected, onSelect }: CategoryPillsProps) {
  return (
    <div className="flex gap-2 overflow-x-auto pb-2" role="group" aria-label="Categories">
      <Pill name={ALL_CATEGORIES} on={selected === null} onClick={() => onSelect(null)} />
      {categories.map((category) => (
        <Pill
          key={category.id}
          name={category.name}
          count={category.count}
          on={selected === category.name}
          onClick={() => onSelect(category.name)}
        />
      ))}
    </div>
  )
}

/** The line under the grid: when it comes into view, the next page loads. */
export function CatalogueSentinel({ hasMore, loading, onMore }: { hasMore: boolean; loading: boolean; onMore: () => void }) {
  const ref = useRef<HTMLDivElement>(null)
  const observable = typeof IntersectionObserver !== 'undefined'
  useEffect(() => {
    const node = ref.current
    if (!node || !hasMore || !observable) return
    const observer = new IntersectionObserver(
      (entries) => entries.some((entry) => entry.isIntersecting) && onMore(),
      { rootMargin: SENTINEL_MARGIN },
    )
    observer.observe(node)
    return () => observer.disconnect()
  }, [hasMore, observable, onMore])

  return (
    <div ref={ref} data-testid="catalogue-sentinel" className="flex justify-center py-4">
      {loading && <Loader2 className="w-5 h-5 animate-spin text-muted-foreground" />}
      {!loading && hasMore && !observable && (
        <Button variant="outline" size="sm" onClick={onMore}>{LOAD_MORE}</Button>
      )}
    </div>
  )
}

interface CatalogueSectionProps extends ConnectProps {
  readonly apps: readonly AppView[]
  readonly total: number | undefined
  readonly loading: boolean
  readonly fetching: boolean
  readonly hasMore: boolean
  readonly onMore: () => void
  readonly categories: readonly CategoryOption[]
  readonly category: string | null
  readonly onCategory: (category: string | null) => void
  readonly viewMode: ViewMode
  readonly onOpen: (app: AppView) => void
}

export function CatalogueSection(props: CatalogueSectionProps) {
  const { apps, total, loading, fetching, hasMore, onMore, categories, category, onCategory, viewMode, onOpen, ...connect } = props
  return (
    <section className="space-y-4" data-testid="all-apps">
      <SectionHeading title={ALL_APPS_TITLE} count={total} />
      <CategoryPills categories={categories} selected={category} onSelect={onCategory} />
      {!loading && apps.length === 0 ? (
        <p className="text-sm text-muted-foreground text-center py-8">{NO_CATALOGUE_MATCH}</p>
      ) : (
        <AppGrid viewMode={viewMode} testId="catalogue-grid">
          {apps.map((app, index) => (
            <CatalogueCard key={app.name} app={app} viewMode={viewMode} index={index} onOpen={onOpen} {...connect} />
          ))}
        </AppGrid>
      )}
      <CatalogueSentinel hasMore={hasMore} loading={loading || (fetching && hasMore)} onMore={onMore} />
    </section>
  )
}

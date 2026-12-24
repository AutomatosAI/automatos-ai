'use client'

/**
 * PRD-286 Wave 2 — All apps: the catalogue without the workspace's connected apps
 * (`exclude_connected=true`), 60 at a time in the server's order (most actions first). The category
 * pills are the top 15 by count.
 *
 * PRD-315 4.3: it shows its first rows, then Show more, so the developer blocks under it can be reached.
 */
import { useState, type ReactNode } from 'react'
import { Loader2 } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { FOCUS_RING } from '@/components/shared/fold/chips'
import { ShowMore } from '@/components/shared/fold/show-more'
import type { ViewMode } from '@/hooks/use-view-mode'
import { cn } from '@/lib/utils'
import { AppGrid, SectionHeading } from './app-grid'
import type { AppView } from './app-view'
import { CatalogueCard } from './catalogue-card'
import { ALL_APPS_TITLE, ALL_CATEGORIES, NO_CATALOGUE_MATCH } from './copy'
import { LoadFailedBlock } from './developer-parts'
import type { ConnectProps } from './needs-connecting-section'
import type { CategoryOption } from './use-tools-page'

/** The section's anchor: where "Connect an app" goes. */
export const ALL_APPS_ID = 'all-apps'
/** The apps drawn before Show more: two rows of cards on a wide screen, or four of the shorter list rows. */
export const CATALOGUE_FIRST: Readonly<Record<ViewMode, number>> = { grid: 8, list: 12 }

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

interface CatalogueRows {
  readonly shown: readonly AppView[]
  readonly total: number
  readonly showMore: () => void
}

/**
 * The first rows; then, at the first Show more, every app loaded so far; then the next page at each one after.
 * The server's total counts apps drawn under Needs connecting too, so it is used only while there are pages left.
 */
function useCatalogueRows({ apps, total, hasMore, onMore, viewMode }: CatalogueSectionProps): CatalogueRows {
  const [everyLoaded, setEveryLoaded] = useState(false)
  return {
    shown: everyLoaded ? apps : apps.slice(0, CATALOGUE_FIRST[viewMode]),
    total: hasMore ? Math.max(total ?? 0, apps.length + 1) : apps.length,
    showMore: () => (everyLoaded ? onMore() : setEveryLoaded(true)),
  }
}

interface CatalogueSectionProps extends ConnectProps {
  readonly apps: readonly AppView[]
  readonly total: number | undefined
  readonly loading: boolean
  readonly error?: boolean
  readonly onRetry?: () => void
  readonly fetching: boolean
  readonly hasMore: boolean
  readonly onMore: () => void
  readonly categories: readonly CategoryOption[]
  readonly category: string | null
  readonly onCategory: (category: string | null) => void
  readonly viewMode: ViewMode
  readonly onOpen: (app: AppView) => void
  readonly noMatchFallback?: ReactNode
}

export function CatalogueSection(props: CatalogueSectionProps) {
  const { apps, total, loading, error, onRetry, fetching, hasMore, categories, category, onCategory, viewMode, onOpen, noMatchFallback, permission, connecting, onConnect } = props
  const rows = useCatalogueRows(props)
  const nextPageLoading = fetching && hasMore && rows.shown.length === apps.length
  return (
    <section
      id={ALL_APPS_ID}
      tabIndex={-1} // "Connect an app" puts the keyboard here
      aria-label={ALL_APPS_TITLE}
      className={cn('scroll-mt-20 space-y-4 rounded-md', FOCUS_RING)}
      data-testid="all-apps"
    >
      <SectionHeading title={ALL_APPS_TITLE} count={total} />
      <CategoryPills categories={categories} selected={category} onSelect={onCategory} />
      {!loading && error && apps.length === 0 ? (
        <LoadFailedBlock onRetry={onRetry ?? (() => {})} testId="catalogue-load-error" />
      ) : !loading && apps.length === 0 ? (
        <div className="space-y-3 py-4">
          <p className="text-sm text-muted-foreground text-center">{NO_CATALOGUE_MATCH}</p>
          {noMatchFallback}
        </div>
      ) : (
        <AppGrid viewMode={viewMode} testId="catalogue-grid">
          {rows.shown.map((app, index) => (
            <CatalogueCard
              key={app.name} app={app} viewMode={viewMode} index={index} onOpen={onOpen}
              permission={permission} connecting={connecting} onConnect={onConnect}
            />
          ))}
        </AppGrid>
      )}
      {(loading || nextPageLoading) && (
        <div className="flex justify-center py-4" data-testid="catalogue-loading">
          <Loader2 className="w-5 h-5 animate-spin text-muted-foreground" />
        </div>
      )}
      {apps.length > 0 && <ShowMore list={rows} testId="all-apps-more" />}
    </section>
  )
}

'use client'

/**
 * PRD-315 4.6 — the Marketplace's Featured and Recommended, and the button that opens them. The button ends the row of
 * tabs and what it opens is drawn under that row, before the tab's results. Closed, or while there is a search, only
 * the row is there. The cards are the ones the page always had, moved here from marketplace-homepage.tsx.
 */
import { ChevronDown, ChevronRight, Download, Sparkles, Star } from 'lucide-react'

import { OUTLINE_BUTTON } from '@/components/shared/fold/chips'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent } from '@/components/ui/card'
import { useToggleFeatured } from '@/hooks/use-marketplace-api'
import type { MarketplaceItem } from '@/hooks/use-marketplace-api'
import { cn } from '@/lib/utils'

import { useMarketplaceAccess } from '../access/marketplace-access'
import { FeaturedShowcaseCard } from '../featured-showcase-card'
import { marketplaceItemKey, type MarketplaceItemRef } from '../marketplace-item-ref'
import { FEATURED_TITLE } from '../public/copy'
import type { MarketplaceShelfState } from './use-marketplace-shelf'

const SHELF_ID = 'marketplace-shelf'
/** How many featured items the rail beside the large card holds. */
const RAIL_SIZE = 4
const THOUSAND = 1000

type OnItemClick = (item: MarketplaceItemRef) => void

function formatInstalls(count: number): string {
  return count >= THOUSAND ? `${(count / THOUSAND).toFixed(1)}k` : count.toString()
}

/** The button at the end of the row of tabs; nothing while there is nothing to open, or a search. */
export function ShelfToggle({ shelf }: { readonly shelf: MarketplaceShelfState }) {
  if (!shelf.offered) return null
  const Chevron = shelf.open ? ChevronDown : ChevronRight
  return (
    <Button
      type="button"
      variant="outline"
      className={cn(OUTLINE_BUTTON, 'gap-2')}
      aria-expanded={shelf.open}
      aria-controls={SHELF_ID}
      onClick={() => shelf.onOpenChange(!shelf.open)}
      data-testid="marketplace-shelf-toggle"
    >
      <Star className="h-4 w-4 shrink-0 text-primary" aria-hidden="true" />
      {shelf.label}
      <Chevron className="h-4 w-4 shrink-0 text-muted-foreground" aria-hidden="true" />
    </Button>
  )
}

interface FeaturedItemsProps {
  readonly items: readonly MarketplaceItem[]
  readonly isAdmin: boolean
  readonly onItemClick: OnItemClick
}

interface RailCardProps {
  readonly item: MarketplaceItem
  readonly onOpen: () => void
  /** An admin's: takes the item off Featured. */
  readonly onToggleFeatured?: () => void
  readonly toggling: boolean
}

function RailCard({ item, onOpen, onToggleFeatured, toggling }: RailCardProps) {
  return (
    <Card className="border-border/40 bg-card/50 backdrop-blur-sm hover:border-primary/20 transition-colors cursor-pointer" onClick={onOpen}>
      <CardContent className="p-3 flex items-center gap-3">
        {item.icon && <span className="text-2xl shrink-0">{item.icon}</span>}
        <div className="flex-1 min-w-0">
          <p className="font-medium text-sm truncate">{item.name}</p>
          <p className="text-xs text-muted-foreground truncate">{item.description}</p>
        </div>
        <div className="flex items-center gap-1 shrink-0">
          {onToggleFeatured && (
            <Button aria-label="Toggle featured"
              variant="ghost"
              size="icon"
              className="h-7 w-7 text-primary/60 hover:text-primary"
              onClick={(e) => { e.stopPropagation(); onToggleFeatured() }}
              disabled={toggling}
            >
              <Star className="h-3 w-3 fill-current" aria-hidden="true" />
            </Button>
          )}
          <span className="text-xs text-muted-foreground">{formatInstalls(item.install_count)}</span>
        </div>
      </CardContent>
    </Card>
  )
}

function FeaturedItems({ items, isAdmin, onItemClick }: FeaturedItemsProps) {
  const toggleFeatured = useToggleFeatured()
  const { signedIn } = useMarketplaceAccess() // a visitor features nothing: no "feature more" prompt
  if (items.length === 0) return null

  const [hero, ...others] = items
  const rail = others.slice(0, RAIL_SIZE)
  const toggle = (item: MarketplaceItem) => toggleFeatured.mutate({ id: item.id, type: item.type })

  return (
    <section>
      <div className="flex items-center gap-2 mb-3">
        <Star className="h-5 w-5 text-primary" aria-hidden="true" />
        <h2 className="text-lg font-semibold">{FEATURED_TITLE}</h2>
      </div>
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="lg:col-span-2">
          <FeaturedShowcaseCard
            item={hero}
            isAdmin={isAdmin}
            onItemClick={() => onItemClick(hero)}
            onToggleFeatured={() => toggle(hero)}
            toggleDisabled={toggleFeatured.isLoading}
          />
        </div>
        <div className="flex flex-col gap-3">
          {rail.map((item) => (
            <RailCard
              key={marketplaceItemKey(item)}
              item={item}
              onOpen={() => onItemClick(item)}
              onToggleFeatured={isAdmin ? () => toggle(item) : undefined}
              toggling={toggleFeatured.isLoading}
            />
          ))}
          {rail.length === 0 && signedIn && (
            <div className="flex-1 flex items-center justify-center text-sm text-muted-foreground p-4">
              Feature more items to fill this section
            </div>
          )}
        </div>
      </div>
    </section>
  )
}

interface RecommendedItemsProps {
  readonly items: readonly MarketplaceItem[]
  readonly title: string
  readonly onItemClick: OnItemClick
}

function RecommendedItems({ items, title, onItemClick }: RecommendedItemsProps) {
  if (items.length === 0) return null
  return (
    <section>
      <div className="flex items-center gap-2 mb-3">
        <Sparkles className="h-5 w-5 text-[hsl(var(--warning))]" aria-hidden="true" />
        <h2 className="text-lg font-semibold">{title}</h2>
      </div>
      <div className="flex gap-3 overflow-x-auto pb-2 scrollbar-thin">
        {items.map((item) => (
          <Card
            key={marketplaceItemKey(item)}
            className="min-w-[200px] max-w-[220px] shrink-0 border-border/40 bg-card/50 backdrop-blur-sm hover:border-primary/20 transition-colors cursor-pointer"
            onClick={() => onItemClick(item)}
          >
            <CardContent className="p-4">
              <div className="flex items-center gap-2 mb-2">
                {item.icon && <span className="text-2xl">{item.icon}</span>}
                <div className="min-w-0">
                  <p className="font-medium text-sm truncate">{item.name}</p>
                  <p className="text-xs text-muted-foreground">{item.creator_name || 'Unknown'}</p>
                </div>
              </div>
              <p className="text-xs text-muted-foreground line-clamp-2 mb-2">{item.description}</p>
              <div className="flex items-center justify-between text-xs text-muted-foreground">
                <span className="flex items-center gap-1">
                  <Download className="h-3 w-3" aria-hidden="true" /> {formatInstalls(item.install_count)}
                </span>
                {item.category && (
                  <Badge variant="outline" className="text-[10px] px-1.5 py-0">{item.category}</Badge>
                )}
              </div>
            </CardContent>
          </Card>
        ))}
      </div>
    </section>
  )
}

export interface ShelfPanelProps {
  readonly shelf: MarketplaceShelfState
  readonly isAdmin: boolean
  readonly onItemClick: OnItemClick
}

/** What the button opens. Its frame stays in the page while closed, so the button always names something there. */
export function ShelfPanel({ shelf, isAdmin, onItemClick }: ShelfPanelProps) {
  if (!shelf.offered) return null
  return (
    <div id={SHELF_ID} hidden={!shelf.open} data-testid="marketplace-shelf">
      {shelf.open && (
        <div className="space-y-6">
          <FeaturedItems items={shelf.featured} isAdmin={isAdmin} onItemClick={onItemClick} />
          <RecommendedItems items={shelf.recommended} title={shelf.recommendedTitle} onItemClick={onItemClick} />
        </div>
      )}
    </div>
  )
}

'use client'

/**
 * PRD-315 4.6 — what the Marketplace puts forward beside its tabs: the featured items, and the recommended ones
 * (Popular for a signed-out visitor). They are behind one button at the end of the row of tabs, closed until a person
 * opens them, so a tab's own results start on the first screen. This browser keeps the choice.
 *
 * While there is a search they are not offered: a search is about the results, and it does not filter these.
 */
import { useEffect, useState } from 'react'

import { useCardState } from '@/components/shared/fold/use-card-state'
import { useFeaturedItems } from '@/hooks/use-marketplace-api'
import type { MarketplaceItem } from '@/hooks/use-marketplace-api'

import { useMarketplaceAccess } from '../access/marketplace-access'
import {
  FEATURED_AND_POPULAR, FEATURED_AND_RECOMMENDED, FEATURED_TITLE, POPULAR_TITLE, RECOMMENDED_TITLE,
} from '../public/copy'

const FEATURED_SHOWN = 5
/** Kept in this browser as `automatos-open-cards.marketplace`. */
const KEPT_AS = 'marketplace'
const SHELF = 'featured'
const SHELF_IDS = [SHELF] as const
const NO_ITEMS: readonly MarketplaceItem[] = []

export interface MarketplaceShelfState {
  readonly featured: readonly MarketplaceItem[]
  readonly recommended: readonly MarketplaceItem[]
  /** "Recommended for You", or Popular for a visitor. */
  readonly recommendedTitle: string
  /** What the button says it opens: both, or the one there is. */
  readonly label: string
  /** There is something to show, and no search. */
  readonly offered: boolean
  readonly open: boolean
  readonly onOpenChange: (open: boolean) => void
}

/**
 * "Recommended for You" signed in; signed out, Popular (the most installed besides the featured). Read once the featured
 * items are known, or could not be read (`featuredSettled`), and an answer for an earlier list of them is dropped.
 */
function useRecommended(
  featured: readonly MarketplaceItem[] | undefined, featuredSettled: boolean,
): readonly MarketplaceItem[] {
  const { source } = useMarketplaceAccess()
  const [items, setItems] = useState<readonly MarketplaceItem[]>(NO_ITEMS)
  useEffect(() => {
    if (!featuredSettled) return
    let latest = true
    source.popular(featured ?? NO_ITEMS)
      .then((read) => { if (latest) setItems(read) })
      .catch((error) => console.warn('[marketplace] the recommendations could not be read', error))
    return () => { latest = false }
  }, [featured, featuredSettled, source])
  return items
}

function labelOf(hasFeatured: boolean, hasRecommended: boolean, signedIn: boolean): string {
  if (!hasRecommended) return FEATURED_TITLE
  if (!hasFeatured) return signedIn ? RECOMMENDED_TITLE : POPULAR_TITLE
  return signedIn ? FEATURED_AND_RECOMMENDED : FEATURED_AND_POPULAR
}

export function useMarketplaceShelf(searchQuery: string): MarketplaceShelfState {
  const { signedIn } = useMarketplaceAccess()
  const { data, isLoading } = useFeaturedItems(FEATURED_SHOWN)
  const recommended = useRecommended(data, !isLoading)
  const cards = useCardState(SHELF_IDS, 'closed', KEPT_AS)
  const featured = data ?? NO_ITEMS
  return {
    featured,
    recommended,
    recommendedTitle: signedIn ? RECOMMENDED_TITLE : POPULAR_TITLE,
    label: labelOf(featured.length > 0, recommended.length > 0, signedIn),
    offered: searchQuery.trim() === '' && featured.length + recommended.length > 0,
    ...cards.bind(SHELF),
  }
}

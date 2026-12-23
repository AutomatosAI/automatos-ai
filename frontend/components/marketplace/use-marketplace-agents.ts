'use client'

import { useState } from 'react'

import { useMarketplaceItemPages } from '@/hooks/use-marketplace-api'

import { normalizeCategory, type MarketplaceAgent } from './marketplace-agent-cards'

/** The server is read a hundred at a time, so a category has enough agents to look through. */
const PAGE_SIZE = 100
/** The agents the tab opens with, and how many each "Show more" adds. */
export const AGENTS_SHOWN_STEP = 24
const STALE_MS = 1000 * 60 * 5
/** The filter that leaves every agent in. */
export const EVERY_CATEGORY = 'all'

interface AgentsQuery {
  /** A unified category's id, or every category. */
  readonly category: string
  readonly search: string
}

/**
 * PRD-315 6.2 — the Marketplace's agents, twenty-four at a time. The search is the server's, so it finds an agent
 * whether or not its card is drawn; a category is looked for among the agents loaded. "Show more" draws the next
 * ones, and reads the server's next page when the loaded ones run out.
 */
export function useMarketplaceAgents({ category, search }: AgentsQuery) {
  const pages = useMarketplaceItemPages({ type: 'agent', search: search || undefined, pageSize: PAGE_SIZE, staleTime: STALE_MS })
  const loaded = pages.items as MarketplaceAgent[]
  const narrowed = category !== EVERY_CATEGORY
  const matching = narrowed ? loaded.filter((agent) => normalizeCategory(agent.category) === category) : loaded

  // How many are drawn belongs to one category and search: another starts at the first ones again.
  const view = `${category}:${search}`
  const [reached, setReached] = useState({ view, count: AGENTS_SHOWN_STEP })
  const count = Math.min(reached.view === view ? reached.count : AGENTS_SHOWN_STEP, matching.length)

  const showMore = async () => {
    if (pages.hasMore && count + AGENTS_SHOWN_STEP > matching.length) await pages.showMore()
    setReached({ view, count: count + AGENTS_SHOWN_STEP })
  }

  const undrawn = count < matching.length
  // Every match loaded so far is drawn: what is left to say is how many agents were looked through.
  const lookingThrough = narrowed && !undrawn
  // While the server holds more, how many match a category is not known.
  const everyMatch = pages.hasMore ? undefined : matching.length
  return {
    agents: matching.slice(0, count),
    isLoading: pages.isLoading,
    isError: pages.isError,
    isFetching: pages.isFetching,
    refetch: () => void pages.refetch(),
    end: {
      shown: lookingThrough ? loaded.length : count,
      total: narrowed && !lookingThrough ? everyMatch : pages.total ?? everyMatch,
      filtered: lookingThrough,
      hasMore: undrawn || pages.hasMore,
      busy: pages.loadingMore,
      onMore: () => void showMore(),
    },
  }
}

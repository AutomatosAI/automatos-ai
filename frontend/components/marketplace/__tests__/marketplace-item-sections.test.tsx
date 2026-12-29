import { cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const fetchPlatformDefaultRoute = vi.hoisted(() => vi.fn())

vi.mock('@/lib/llm-defaults', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/lib/llm-defaults')>()
  return {
    ...actual,
    fetchPlatformDefaultRoute: (...args: unknown[]) => fetchPlatformDefaultRoute(...args),
  }
})

import {
  MEMBER_ACCESS,
  MarketplaceAccessProvider,
  type MarketplaceAccess,
} from '../access/marketplace-access'
import { MEMBER_SOURCE } from '../access/member-source'
import type { MarketplaceItem } from '../marketplace-homepage'
import { ItemModelSection } from '../marketplace-item-sections'

const VISITOR_ACCESS: MarketplaceAccess = {
  signedIn: false,
  requireSignIn: () => true,
  source: MEMBER_SOURCE,
}

const ITEM_WITHOUT_MODEL: MarketplaceItem = {
  id: 42,
  name: 'Public Research Agent',
  description: 'Finds public sources.',
  type: 'agent',
  category: 'research',
  creator_name: 'Automatos',
  tags: [],
  install_count: 10,
  is_featured: false,
  version: '1.0.0',
  metadata: {},
  created_at: '2026-10-01T00:00:00Z',
  updated_at: '2026-10-01T00:00:00Z',
}

beforeEach(() => {
  fetchPlatformDefaultRoute.mockReset()
})

afterEach(() => {
  cleanup()
})

describe('ItemModelSection platform default gating', () => {
  it('makes zero calls to fetchPlatformDefaultRoute and logs zero errors when signed out', async () => {
    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {})
    try {
      fetchPlatformDefaultRoute.mockResolvedValue({
        provider: 'platform-provider',
        model_id: 'platform-provider/default-model',
      })

      render(
        <MarketplaceAccessProvider access={VISITOR_ACCESS}>
          <ItemModelSection item={ITEM_WITHOUT_MODEL} />
        </MarketplaceAccessProvider>,
      )

      await Promise.resolve()
      expect(fetchPlatformDefaultRoute).not.toHaveBeenCalled()
      expect(errorSpy).not.toHaveBeenCalled()
      expect(screen.queryByText('platform-provider/default-model')).toBeNull()
      expect(screen.queryByText('platform-provider')).toBeNull()
    } finally {
      errorSpy.mockRestore()
    }
  })

  it('calls fetchPlatformDefaultRoute and renders the fallback route when signed in with default MEMBER_ACCESS', async () => {
    fetchPlatformDefaultRoute.mockResolvedValue({
      provider: 'platform-provider',
      model_id: 'platform-provider/default-model',
    })

    render(<ItemModelSection item={ITEM_WITHOUT_MODEL} />)

    await waitFor(() => expect(fetchPlatformDefaultRoute).toHaveBeenCalledTimes(1))
    expect(await screen.findByText('platform-provider/default-model')).toBeInTheDocument()
    expect(screen.getByText('platform-provider')).toBeInTheDocument()
  })

  it('resets the fallback route to empty when signedIn transitions from true to false', async () => {
    fetchPlatformDefaultRoute.mockResolvedValue({
      provider: 'platform-provider',
      model_id: 'platform-provider/default-model',
    })

    const { rerender } = render(
      <MarketplaceAccessProvider access={MEMBER_ACCESS}>
        <ItemModelSection item={ITEM_WITHOUT_MODEL} />
      </MarketplaceAccessProvider>,
    )

    expect(await screen.findByText('platform-provider/default-model')).toBeInTheDocument()
    expect(fetchPlatformDefaultRoute).toHaveBeenCalledTimes(1)

    rerender(
      <MarketplaceAccessProvider access={VISITOR_ACCESS}>
        <ItemModelSection item={ITEM_WITHOUT_MODEL} />
      </MarketplaceAccessProvider>,
    )

    await waitFor(() => expect(screen.queryByText('platform-provider/default-model')).toBeNull())
    expect(fetchPlatformDefaultRoute).toHaveBeenCalledTimes(1)
  })
})

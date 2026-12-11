/**
 * A Marketplace listing names its creator by display name, and there may be none: the API then sends
 * `creator_name: null`. The card shows 'Unknown' there, as the agent card and the item modal do.
 */
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { MarketplaceCard } from '../marketplace-card'
import type { MarketplaceItem } from '../marketplace-homepage'

function item(creatorName: string | null): MarketplaceItem {
  return {
    id: 3, type: 'agent', name: 'Inbox helper', description: 'Sorts the inbox.', creator_name: creatorName,
    tags: [], install_count: 0, is_featured: false, version: '1.0.0', metadata: {}, created_at: '', updated_at: '',
  }
}

afterEach(() => {
  cleanup()
})

describe('MarketplaceCard creator line', () => {
  it('shows Unknown when the listing names no creator', () => {
    render(<MarketplaceCard item={item(null)} onClick={() => undefined} />)

    expect(screen.getByText('Unknown')).toBeTruthy()
  })

  it('shows the creator display name when there is one', () => {
    render(<MarketplaceCard item={item('Ana Silva')} onClick={() => undefined} />)

    expect(screen.getByText('Ana Silva')).toBeTruthy()
    expect(screen.queryByText('Unknown')).toBeNull()
  })
})

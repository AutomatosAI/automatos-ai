/**
 * The widget catalogue names a widget's developer by display name, and there may be none: the API then sends
 * `developer_name: null`. The card shows 'Unknown' there, as the Marketplace card does for a creator.
 */
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

vi.mock('@/hooks/use-system-config-api', () => ({ useSystemIcons: () => ({ data: {} }) }))

import { WidgetCard } from '../WidgetCard'
import type { MarketplaceWidgetSummary } from '../WidgetCard'

function widget(developerName: string | null): MarketplaceWidgetSummary {
  return {
    id: 'w-1', name: 'example-widget', display_name: 'Example widget', description: 'Shows things.',
    developer_name: developerName, icon_url: null, categories: [], pricing_type: 'free', price_cents: null,
    install_count: 0, rating_average: 0, rating_count: 0, version: '1.0.0',
  }
}

afterEach(() => {
  cleanup()
})

describe('WidgetCard developer line', () => {
  it('shows Unknown when the widget names no developer', () => {
    render(<WidgetCard widget={widget(null)} onClick={() => undefined} />)

    expect(screen.getByText('Unknown')).toBeTruthy()
  })

  it('shows the developer display name when there is one', () => {
    render(<WidgetCard widget={widget('Ada Lovelace')} onClick={() => undefined} />)

    expect(screen.getByText('Ada Lovelace')).toBeTruthy()
    expect(screen.queryByText('Unknown')).toBeNull()
  })
})

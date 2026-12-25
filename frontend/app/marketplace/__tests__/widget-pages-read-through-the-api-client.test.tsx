/** The widget list and the developer's page read through the shared API client, as every page does. */
import type { ReactNode } from 'react'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const { get, push } = vi.hoisted(() => ({ get: vi.fn(), push: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: { get } }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push }) }))
vi.mock('next/link', () => ({
  default: ({ href, children, title }: { href: string; children: ReactNode; title?: string }) => <a href={href} title={title}>{children}</a>,
}))
vi.mock('@/components/layout/main-layout', () => ({ MainLayout: ({ children }: { children: ReactNode }) => <main>{children}</main> }))
vi.mock('@/components/shared/page-header', () => ({ PageHeader: () => null }))
vi.mock('@/hooks/use-system-config-api', () => ({ useSystemIcons: () => ({ data: {} }) }))
// jsdom has no layout for the real menu: each choice is a plain button here.
vi.mock('@/components/ui/select', async () => {
  const { createContext, useContext } = await import('react')
  const Choose = createContext<(value: string) => void>(() => undefined)
  return {
    Select: ({ children, onValueChange }: { children: ReactNode; onValueChange: (value: string) => void }) => (
      <Choose.Provider value={onValueChange}>{children}</Choose.Provider>
    ),
    SelectTrigger: () => null,
    SelectValue: () => null,
    SelectContent: ({ children }: { children: ReactNode }) => <div>{children}</div>,
    SelectItem: function SelectItem({ value, children }: { value: string; children: ReactNode }) {
      const choose = useContext(Choose)
      return <button onClick={() => choose(value)}>{children}</button>
    },
  }
})

import DeveloperDashboardPage from '../developer/page'
import WidgetMarketplacePage from '../widgets/page'

const ROOT = '/api/widget-marketplace'
const WIDGET = {
  id: 'w-1', name: 'price-list', display_name: 'Price list', description: 'Shows your prices.', developer_name: null,
  icon_url: null, categories: [], pricing_type: 'free', price_cents: null, install_count: 3, rating_average: 0,
  rating_count: 0, version: '1.0.0', status: 'published', created_at: '', updated_at: '',
}

/** The server's answer to the list: one page of widgets and how many match in all. */
const listed = (widgets: object[], total = widgets.length) => ({ widgets, total, page: 1, page_size: 24 })

beforeEach(() => {
  push.mockReset()
  get.mockReset().mockImplementation(async (path: string) => {
    if (path.startsWith(`${ROOT}/widgets?`)) return listed([WIDGET])
    if (path === `${ROOT}/developer/widgets`) return [WIDGET]
    if (path === `${ROOT}/developer/analytics`) return { total_widgets: 1, total_installs: 3, average_rating: 0, total_reviews: 0 }
    return []
  })
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('the widget pages', () => {
  it('list the widgets of the marketplace', async () => {
    render(<WidgetMarketplacePage />)
    expect(await screen.findByText('Price list')).toBeInTheDocument()
    expect(get).toHaveBeenCalledWith(`${ROOT}/widgets?sort=popular&page=1&page_size=24`)
    expect(get).toHaveBeenCalledWith(`${ROOT}/featured`)
    expect(get).toHaveBeenCalledWith(`${ROOT}/categories`)
  })

  it('open the widget that is clicked', async () => {
    render(<WidgetMarketplacePage />)
    fireEvent.click(await screen.findByText('Price list'))
    expect(push).toHaveBeenCalledWith('/marketplace/widgets/w-1')
  })

  it('show a widget that has no categories', async () => {
    get.mockImplementation(async (path: string) =>
      path.startsWith(`${ROOT}/widgets?`) ? listed([{ ...WIDGET, categories: null }]) : [])
    render(<WidgetMarketplacePage />)
    expect(await screen.findByText('Price list')).toBeInTheDocument()
  })

  it('ask for the words typed, the order chosen and the next page as the server names them', async () => {
    get.mockImplementation(async (path: string) =>
      path.startsWith(`${ROOT}/widgets?`) ? listed([WIDGET], 25) : [])
    render(<WidgetMarketplacePage />)
    await screen.findByText('Price list')

    fireEvent.change(screen.getByPlaceholderText(/Search widgets/), { target: { value: 'price' } })
    await waitFor(() => expect(get).toHaveBeenCalledWith(`${ROOT}/widgets?q=price&sort=popular&page=1&page_size=24`))

    fireEvent.click(screen.getByRole('button', { name: 'Highest Rated' }))
    await waitFor(() => expect(get).toHaveBeenCalledWith(`${ROOT}/widgets?q=price&sort=rating&page=1&page_size=24`))

    fireEvent.click(await screen.findByRole('button', { name: 'Next' }))
    await waitFor(() => expect(get).toHaveBeenCalledWith(`${ROOT}/widgets?q=price&sort=rating&page=2&page_size=24`))
  })

  it("list the developer's own widgets", async () => {
    render(<DeveloperDashboardPage />)
    expect(await screen.findByText('Price list')).toBeInTheDocument()
    expect(get).toHaveBeenCalledWith(`${ROOT}/developer/analytics`)
  })

  it("say when the developer's widgets could not be read, and read them again", async () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    get.mockRejectedValue(new Error('network'))
    render(<DeveloperDashboardPage />)
    expect(await screen.findByText('Failed to load your widgets.')).toBeInTheDocument()

    get.mockImplementation(async (path: string) => (path.endsWith('/widgets') ? [WIDGET] : null))
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    await waitFor(() => expect(screen.getByText('Price list')).toBeInTheDocument())
  })
})

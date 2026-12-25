/**
 * PRD-315 8.5: a widget's page removed it from the workspace on the click. It asks first now, naming the widget, and a
 * refusal leaves the question open. The page also reads what the server sends: which widgets are added, and the reviews.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), delete: vi.fn() }))
const toast = vi.hoisted(() => Object.assign(vi.fn(), { error: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast }))
vi.mock('next/navigation', () => ({ useParams: () => ({ id: 'w-1' }), useRouter: () => ({ push: vi.fn() }) }))
vi.mock('@/components/layout/main-layout', () => ({ MainLayout: ({ children }: { children: React.ReactNode }) => <main>{children}</main> }))

import WidgetDetailPage from '../page'

const INSTALL_PATH = '/api/widget-marketplace/widgets/w-1/install'
const WIDGET = {
  id: 'w-1', name: 'price-list', display_name: 'Price list', description: 'Shows your prices.', long_description: null,
  developer_name: null, icon_url: null, screenshots: [], readme: null, changelog: null, categories: [], version: '1.0.0',
  bundle_size: null, permissions: [], pricing_type: 'free', price_cents: null, install_count: 3, rating_average: 0,
  rating_count: 0, published_at: '2026-10-01T00:00:00Z', min_plan: null,
}

/** Adds the widget, presses Remove from Workspace, and hands back the question. */
async function askToRemove(): Promise<HTMLElement> {
  render(<WidgetDetailPage />)
  fireEvent.click(await screen.findByRole('button', { name: 'Add to Workspace' }))
  fireEvent.click(await screen.findByRole('button', { name: 'Remove from Workspace' }))
  return screen.getByRole('alertdialog', { name: 'Remove Price list from this workspace?' })
}

const press = (question: HTMLElement, name: string) => fireEvent.click(within(question).getByRole('button', { name }))

beforeEach(() => {
  for (const call of [...Object.values(api), toast, toast.error]) call.mockReset()
  api.get.mockImplementation(async (path: string) => (path.endsWith('/widgets/w-1') ? WIDGET : []))
  api.post.mockResolvedValue({})
})
afterEach(cleanup)

describe('what a widget’s page reads from the server', () => {
  const answer = (path: string, data: unknown) =>
    api.get.mockImplementation(async (asked: string) => (asked === path ? data : asked.endsWith('/widgets/w-1') ? WIDGET : []))

  it('offers Remove for a widget that was added before the page opened', async () => {
    answer('/api/widget-marketplace/installed', [{ id: 'i-9', widget_id: 'w-1' }])
    render(<WidgetDetailPage />)
    expect(await screen.findByRole('button', { name: 'Remove from Workspace' })).toBeInTheDocument()
  })

  it('counts the reviews', async () => {
    const review = { id: 'r-1', user_id: null, rating: 4, body: 'Does the job.', created_at: '2026-10-02T00:00:00Z' }
    answer('/api/widget-marketplace/widgets/w-1/reviews', { reviews: [review], total: 1 })
    render(<WidgetDetailPage />)
    fireEvent.mouseDown(await screen.findByRole('tab', { name: /Reviews/ }), { button: 0 })
    expect(await screen.findByText('Reviews (1)')).toBeInTheDocument()
    expect(screen.getByText('Does the job.')).toBeInTheDocument()
  })
})

describe('a widget saved without its optional lists', () => {
  it('opens, with no categories, permissions or screenshots', async () => {
    const bare = { ...WIDGET, screenshots: null, categories: null, permissions: null }
    api.get.mockImplementation(async (path: string) => (path.endsWith('/widgets/w-1') ? bare : []))
    render(<WidgetDetailPage />)
    expect(await screen.findByRole('heading', { name: 'Price list' })).toBeInTheDocument()
    expect(screen.queryByText('Categories')).not.toBeInTheDocument()
    expect(screen.queryByText('Permissions')).not.toBeInTheDocument()
    fireEvent.mouseDown(screen.getByRole('tab', { name: 'Screenshots' }), { button: 0 })
    expect(await screen.findByText('No screenshots available')).toBeInTheDocument()
  })
})

describe('Remove from Workspace on a widget’s page', () => {
  it('asks first, and Cancel removes nothing', async () => {
    const question = await askToRemove()
    expect(question).toHaveTextContent('You can add it again from the Marketplace.')
    press(question, 'Cancel')
    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()
    expect(api.delete).not.toHaveBeenCalled()
  })

  it('removes it on Remove, and offers to add it again', async () => {
    api.delete.mockResolvedValue({ detail: 'Widget uninstalled' })
    press(await askToRemove(), 'Remove')
    expect(await screen.findByRole('button', { name: 'Add to Workspace' })).toBeInTheDocument()
    expect(api.delete).toHaveBeenCalledWith(INSTALL_PATH)
    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()
  })

  it('stays open and says so when the server refuses', async () => {
    api.delete.mockRejectedValue(new Error('Permission denied: workspace:manage'))
    press(await askToRemove(), 'Remove')
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith('Price list was not removed', { description: 'Try again in a moment.' }))
    expect(screen.getByRole('alertdialog')).toBeInTheDocument()
  })
})

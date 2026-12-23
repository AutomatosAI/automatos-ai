/**
 * PRD-315 4.12 — the panel of tables, images and formulas has one filter by kind and no row of tabs. The filter offers
 * every kind the tabs did, whatever the server lists.
 */
import type { ReactNode } from 'react'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const request = vi.hoisted(() => vi.fn())
const toastError = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ apiClient: { request } }))
vi.mock('sonner', () => ({ toast: { error: toastError } }))
vi.mock('framer-motion', () => ({ motion: { div: ({ children }: { children?: ReactNode }) => <div>{children}</div> } }))
// The select's own drawing is not under test: its options, as text.
vi.mock('@/components/ui/select', () => {
  const Plain = ({ children }: { children?: ReactNode }) => <div>{children}</div>
  return { Select: Plain, SelectContent: Plain, SelectTrigger: Plain, SelectValue: () => null, SelectItem: ({ children }: { children?: ReactNode }) => <div role="option" aria-selected={false}>{children}</div> }
})

import { MultimodalKnowledgePanel, typeChoices } from '../MultimodalKnowledgePanel'

beforeEach(() => {
  toastError.mockReset()
  request.mockReset().mockImplementation(async (path: string) => (path === '/api/knowledge/types' ? [] : null))
  vi.spyOn(console, 'log').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('the figures above the list (PRD-315 6.10)', () => {
  it('are one line, by kind', async () => {
    const stats = { total_items: 1204, by_type: { table: 900, image: 1 }, by_status: {} }
    request.mockImplementation(async (path: string) => (path === '/api/knowledge/types' ? [] : path.includes('stats') ? stats : null))
    render(<MultimodalKnowledgePanel />)
    const line = await screen.findByRole('list', { name: 'Extracted from your documents, by kind' })
    expect(within(line).getAllByRole('listitem').map((item) => item.textContent)).toEqual(['1,204 items', '900 tables', '1 image', '0 formulas'])
  })
})

describe('the kinds to filter by', () => {
  it('are the four the tabs had when the server lists none, and no tabs are drawn', async () => {
    render(<MultimodalKnowledgePanel />)
    await waitFor(() => expect(screen.getByText('No knowledge items found')).toBeInTheDocument())
    expect(screen.getAllByRole('option').map((option) => option.textContent)).toEqual(['All Types', 'Tables', 'Images', 'Formulas', 'Diagrams'])
    expect(screen.queryByRole('tab')).toBeNull()
  })

  it("take the server's names and its other kinds, each once", () => {
    expect(typeChoices([{ type_name: 'image', display_name: 'Pictures' }, { type_name: 'memory', display_name: '' }])).toEqual([
      { value: 'table', label: 'Tables' }, { value: 'image', label: 'Pictures' }, { value: 'formula', label: 'Formulas' },
      { value: 'diagram', label: 'Diagrams' }, { value: 'memory', label: 'Memory' },
    ])
  })
})

describe('one item (PRD-315 8.5)', () => {
  const ITEM = { id: 4, kb_type: 'table', knowledge_type: 'table', title: 'Quarterly revenue', created_at: '2026-01-02T00:00:00Z' }
  const DELETE = ['/api/knowledge/items/4', { method: 'DELETE' }] as const
  const question = () => screen.findByRole('alertdialog')
  const answer = async (name: string) => fireEvent.click(within(await question()).getByRole('button', { name }))

  /** The search answers the item; opening it or deleting it answers `onItem`. */
  function serves(onItem: () => Promise<unknown>) {
    request.mockImplementation(async (path: string) => {
      if (path.startsWith('/api/knowledge/items/')) return onItem()
      if (path === '/api/knowledge/types') return []
      return path.includes('/search') ? [ITEM] : null
    })
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    vi.spyOn(console, 'warn').mockImplementation(() => undefined)
  }

  async function choose(action: string) {
    render(<MultimodalKnowledgePanel />)
    fireEvent.keyDown(await screen.findByRole('button', { name: 'Knowledge item actions' }), { key: 'Enter' })
    fireEvent.click(await screen.findByRole('menuitem', { name: action }))
  }

  it('is deleted only after the question that names it', async () => {
    serves(async () => ({}))
    await choose('Delete')
    expect(await question()).toHaveTextContent('Delete Quarterly revenue?')
    expect(request).not.toHaveBeenCalledWith(...DELETE)
    await answer('Delete')
    await waitFor(() => expect(request).toHaveBeenCalledWith(...DELETE))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
  })

  it('a refused delete is said, and the question stays', async () => {
    serves(() => Promise.reject(new Error('Not found')))
    await choose('Delete')
    await answer('Delete')
    await waitFor(() => expect(toastError).toHaveBeenCalledWith('Quarterly revenue was not deleted', { description: 'Not found' }))
    expect(await question()).toBeInTheDocument()
  })

  it('one that does not open says so', async () => {
    serves(() => Promise.reject(new Error('Not found')))
    await choose('View Details')
    await waitFor(() => expect(toastError).toHaveBeenCalledWith('Quarterly revenue did not open', { description: 'Not found' }))
  })
})

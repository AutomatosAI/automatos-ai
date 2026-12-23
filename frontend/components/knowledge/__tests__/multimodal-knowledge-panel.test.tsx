/**
 * PRD-315 4.12 — the panel of tables, images and formulas has one filter by kind and no row of tabs. The filter offers
 * every kind the tabs did, whatever the server lists.
 */
import type { ReactNode } from 'react'
import { cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const request = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ apiClient: { request } }))
vi.mock('framer-motion', () => ({ motion: { div: ({ children }: { children?: ReactNode }) => <div>{children}</div> } }))
// The select's own drawing is not under test: its options, as text.
vi.mock('@/components/ui/select', () => {
  const Plain = ({ children }: { children?: ReactNode }) => <div>{children}</div>
  return { Select: Plain, SelectContent: Plain, SelectTrigger: Plain, SelectValue: () => null, SelectItem: ({ children }: { children?: ReactNode }) => <div role="option" aria-selected={false}>{children}</div> }
})

import { MultimodalKnowledgePanel, typeChoices } from '../MultimodalKnowledgePanel'

beforeEach(() => {
  request.mockReset().mockImplementation(async (path: string) => (path === '/api/knowledge/types' ? [] : null))
  vi.spyOn(console, 'log').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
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

/**
 * PRD-315 2.10 — a database card writes when it was last read in words, never as the server's raw timestamp.
 * PRD-315 4.13 — the page's head has Add database; the card has a button of its own only before the first one.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'

import { dateValue } from '@/lib/dashboards/format'

import { DatabaseSourcesCard, type DatabaseSource } from '../database-sources-card'

const LAST_SYNCED = '2026-02-25T16:02:28.672843'

function renderCard(lastSynced: string) {
  const source: DatabaseSource = {
    id: 1, name: 'Sales', dialect: 'postgresql', status: 'active', tables_count: 4, last_synced: lastSynced, credential_id: 1,
  }
  return render(
    <DatabaseSourcesCard
      sources={[source]} loading={false} activeId={1}
      onSelect={vi.fn()} onSync={vi.fn()} onAdd={vi.fn()} onDelete={vi.fn()}
    />,
  )
}

afterEach(cleanup)

describe('DatabaseSourcesCard', () => {
  it('writes the last sync as a day and a time', () => {
    const { container } = renderCard(LAST_SYNCED)
    expect(container.textContent).toContain(`Last synced ${dateValue(LAST_SYNCED, true)}`)
    expect(container.textContent).toContain('Feb')
    expect(container.textContent).not.toMatch(/T16:02|672843/)
  })

  it('has a button that adds one only before the first', () => {
    renderCard(LAST_SYNCED)
    expect(screen.queryByRole('button', { name: /Add/ })).toBeNull()
    cleanup()
    const add = vi.fn()
    render(<DatabaseSourcesCard sources={[]} loading={false} activeId={undefined} onSelect={vi.fn()} onSync={vi.fn()} onAdd={add} onDelete={vi.fn()} />)
    fireEvent.click(screen.getByRole('button', { name: 'Add Your First Database' }))
    expect(add).toHaveBeenCalledTimes(1)
  })

  it('leaves words that are no date as they are', () => {
    renderCard('Never')
    expect(screen.getByText(/Last synced Never/)).toBeInTheDocument()
  })

  it('hides Add Your First Database for non-admins and renders nothing while loading (PRD-318 D8)', () => {
    render(
      <DatabaseSourcesCard
        sources={[]} loading={false} activeId={undefined} addPermission="no"
        onSelect={vi.fn()} onSync={vi.fn()} onAdd={vi.fn()} onDelete={vi.fn()}
      />,
    )
    expect(screen.queryByRole('button', { name: /Add/ })).toBeNull()
    expect(screen.getByText('Ask an owner or admin to add a database.')).toBeInTheDocument()
    cleanup()
    render(
      <DatabaseSourcesCard
        sources={[]} loading={false} activeId={undefined} addPermission="unknown"
        onSelect={vi.fn()} onSync={vi.fn()} onAdd={vi.fn()} onDelete={vi.fn()}
      />,
    )
    expect(screen.queryByRole('button', { name: /Add/ })).toBeNull()
    expect(screen.queryByText('Ask an owner or admin to add a database.')).toBeNull()
  })
})

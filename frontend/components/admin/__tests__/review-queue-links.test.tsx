/**
 * PRD-315 D6 — Workspace Admin links to the theme and the plugin review queue, for whoever may open them: an operator
 * of the install, and only the queues the edition has.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'

const role = vi.hoisted(() => ({ current: null as null | { isAdmin: boolean } }))
const edition = vi.hoisted(() => ({ has: (_href: string): boolean => true }))
vi.mock('@/contexts/role-context', () => ({ useSystemRoleOptional: () => role.current }))
vi.mock('@/lib/auth-edition', () => ({ isRouteAvailableInEdition: (href: string) => edition.has(href) }))

import { ReviewQueueLinks } from '../review-queue-links'

const links = () => screen.queryAllByRole('link').map((link) => link.getAttribute('href'))

beforeEach(() => {
  role.current = { isAdmin: true }
  edition.has = () => true
})
afterEach(cleanup)

describe('the review queues on Workspace Admin', () => {
  it('links an operator to both, each by its page name', () => {
    render(<ReviewQueueLinks />)
    expect(links()).toEqual(['/admin/themes', '/admin/plugins'])
    expect(screen.getByRole('link', { name: /Theme Review Queue/ })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /Plugin Approval Queue/ })).toBeInTheDocument()
  })

  it('leaves out a queue the edition does not have', () => {
    edition.has = (href) => href !== '/admin/plugins'
    render(<ReviewQueueLinks />)
    expect(links()).toEqual(['/admin/themes'])
  })

  it.each([
    ['someone who is not an operator', { isAdmin: false }],
    ['someone whose role is not known yet', null],
  ])('draws nothing for %s', (_who, current) => {
    role.current = current
    const { container } = render(<ReviewQueueLinks />)
    expect(container).toBeEmptyDOMElement()
  })
})

describe('where they are', () => {
  it('Workspace Admin draws them', async () => {
    const { readFileSync } = await import('fs')
    const { resolve } = await import('path')
    const page = readFileSync(resolve(__dirname, '../../../app/admin/workspaces/page.tsx'), 'utf8')
    expect(page).toContain('<ReviewQueueLinks />')
  })
})

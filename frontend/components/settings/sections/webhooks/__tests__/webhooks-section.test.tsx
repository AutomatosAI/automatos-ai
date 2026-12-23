/**
 * PRD-293 US-409 — Settings → Webhooks on the section frame: the workspace's webhook address.
 *
 * The server gives the address to the workspace's owners and admins and leaves it out for every other role. The
 * section shows it when it is there, with copy and an example request, and otherwise says who can see it; the
 * Playbook card and the link to Channels are the same for everyone. A workspace that did not load shows the
 * failed card with Retry, and Retry reads it again. Read-only shows the address as text with no copy button.
 * Nothing here is saved, so there is never a Save bar.
 */
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const workspaceState = vi.hoisted(() => ({
  current: null as Record<string, unknown> | null,
  isLoading: false,
  refresh: vi.fn(),
}))

vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({
    workspace: workspaceState.current, isLoading: workspaceState.isLoading, refreshWorkspace: workspaceState.refresh,
  }),
}))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/webhooks',
}))
// Replace address has its own test file; its client is a double here, so nothing is sent.
vi.mock('@/lib/settings/webhook-address', () => ({
  previewWebhookAddressReplace: () => new Promise(() => {}),
  replaceWebhookAddress: vi.fn(),
}))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))

import { SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { COPY_ADDRESS, WEBHOOK_ADDRESS_HIDDEN_TEXT } from '../copy'
import { WebhooksSection } from '../webhooks-section'

const ADDRESS = 'https://api.example.test/api/webhooks/ws/abcd'

function workspace(role: string, webhookUrl?: string) {
  return { id: 'ws-1', name: 'Acme', slug: 'acme', plan: 'basic', role, planLimits: {}, webhookUrl }
}

function renderSection(readOnly = false) {
  return render(<WebhooksSection isOperator={false} readOnly={readOnly} />)
}

beforeEach(() => {
  workspaceState.current = null
  workspaceState.isLoading = false
  workspaceState.refresh.mockReset()
})
afterEach(() => {
  cleanup()
})

describe('Settings → Webhooks', () => {
  it('shows the address when the server gives it, with copy and an example; no Save bar', () => {
    workspaceState.current = workspace('admin', ADDRESS)
    renderSection()

    expect(screen.getByDisplayValue(ADDRESS)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: COPY_ADDRESS })).toBeInTheDocument()
    expect(screen.getByTestId('webhook-example')).toHaveTextContent(`POST ${ADDRESS}`)
    expect(screen.queryByText(WEBHOOK_ADDRESS_HIDDEN_TEXT)).not.toBeInTheDocument()
    expect(screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)).toBeNull()
  })

  it('says who can see the address when the server leaves it out', () => {
    workspaceState.current = workspace('viewer')
    renderSection()

    expect(screen.getByText(WEBHOOK_ADDRESS_HIDDEN_TEXT)).toBeInTheDocument()
    expect(screen.queryByRole('textbox')).not.toBeInTheDocument()
    expect(screen.getByText('Playbook Webhooks')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /Go to Playbooks/ })).toHaveAttribute('href', '/assignments?tab=playbooks')
  })

  it('links to Channels by its section address', () => {
    workspaceState.current = workspace('owner', ADDRESS)
    renderSection()

    expect(screen.getByRole('link', { name: 'Open Channels' })).toHaveAttribute('href', '/settings/channels')
  })

  it('read-only shows the address as text, with no copy button', () => {
    workspaceState.current = workspace('admin', ADDRESS)
    renderSection(true)

    expect(screen.getByTestId('setting-row-value')).toHaveTextContent(ADDRESS)
    expect(screen.queryByRole('textbox')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: COPY_ADDRESS })).toBeNull()
  })

  it('shows the failed card with Retry when the workspace did not load, and Retry reads it again', () => {
    renderSection()

    expect(screen.getByText('Webhooks did not load')).toBeInTheDocument()
    expect(screen.getByText('Nothing was changed. The webhook address keeps working as it is.')).toBeInTheDocument()
    expect(screen.queryByText(WEBHOOK_ADDRESS_HIDDEN_TEXT)).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(workspaceState.refresh).toHaveBeenCalledOnce()
  })

  it('shows the loading shape while the workspace is read', () => {
    workspaceState.isLoading = true
    renderSection()

    expect(screen.getByTestId('page-loading')).toBeInTheDocument()
    expect(screen.queryByText('Webhooks did not load')).toBeNull()
  })
})

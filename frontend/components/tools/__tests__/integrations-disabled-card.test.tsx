// PRD-233 S2 — the Tools page must not show an empty grid as if nothing
// exists: without a Composio key it says integrations are disabled, why, and
// how to fix it. Pure component test — no hooks, no network.

import { describe, it, expect, afterEach, beforeEach, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'
import React from 'react'

const { edition } = vi.hoisted(() => ({ edition: { local: true, saas: false } }))
vi.mock('@/lib/auth-edition', () => ({
  get isLocal() {
    return edition.local
  },
  get isSaaS() {
    return edition.saas
  },
}))

import {
  IntegrationsDisabledCard,
  INTEGRATIONS_DISABLED_NO_KEY_TITLE,
  INTEGRATIONS_DISABLED_TITLE,
  CATALOGUE_SYNCING_TITLE,
  CATALOGUE_SYNC_FAILED_TITLE,
} from '../integrations-disabled-card'
import type { IntegrationsStatus } from '@/hooks/use-tools-api'

beforeEach(() => {
  edition.local = true
  edition.saas = false
})
afterEach(() => cleanup())

const noKey: IntegrationsStatus = {
  available: false,
  reason: 'COMPOSIO_KEY is not configured',
  key_configured: false,
  apps_cached: 0,
  last_sync: null,
  sync_status: null,
  sync_error: null,
}

const keyed = { available: true, reason: null, key_configured: true, sync_error: null }

describe('PRD-233 S2 — IntegrationsDisabledCard', () => {
  it('renders the honest disabled state with the fix and the reason when there is no key', () => {
    render(<IntegrationsDisabledCard status={noKey} />)
    const card = screen.getByTestId('integrations-disabled')
    expect(card).toHaveAttribute('role', 'alert')
    expect(screen.getByText(INTEGRATIONS_DISABLED_NO_KEY_TITLE)).toBeInTheDocument()
    const text = card.textContent || ''
    expect(text).toContain('Add COMPOSIO_KEY to .env, then docker compose up -d backend')
    // The user's route back: the Sync button on this page (PRD-286 W2: it left the Marketplace).
    expect(text).toContain('press Sync on this page')
    expect(text).not.toContain('Marketplace')
    expect(text).toContain('Reason: COMPOSIO_KEY is not configured')
    expect(text).toContain('Native platform tools keep working')
  })

  it('names the generic title (and the reason) when a key is set but the SDK is missing', () => {
    render(
      <IntegrationsDisabledCard
        status={{ ...noKey, key_configured: true, reason: 'Composio SDK is not installed (composio-core package missing)' }}
      />,
    )
    expect(screen.getByText(INTEGRATIONS_DISABLED_TITLE)).toBeInTheDocument()
    expect(screen.queryByText(INTEGRATIONS_DISABLED_NO_KEY_TITLE)).not.toBeInTheDocument()
    expect(screen.getByTestId('integrations-disabled').textContent).toContain('composio-core package missing')
  })

  it('renders nothing when integrations are available', () => {
    const { container } = render(
      <IntegrationsDisabledCard
        status={{ ...keyed, apps_cached: 880, last_sync: '2026-08-29T00:00:00Z', sync_status: 'completed' }}
      />,
    )
    expect(container).toBeEmptyDOMElement()
    expect(screen.queryByTestId('integrations-disabled')).not.toBeInTheDocument()
  })

  it('renders nothing while the status is still loading', () => {
    const { container } = render(<IntegrationsDisabledCard status={undefined} />)
    expect(container).toBeEmptyDOMElement()
  })

  it('says the catalogue is syncing on a keyed boot with an empty cache', () => {
    render(<IntegrationsDisabledCard status={{ ...keyed, apps_cached: 0, last_sync: null, sync_status: 'running' }} />)
    expect(screen.getByTestId('integrations-syncing')).toBeInTheDocument()
    expect(screen.getByText(CATALOGUE_SYNCING_TITLE)).toBeInTheDocument()
    expect(screen.queryByTestId('integrations-disabled')).not.toBeInTheDocument()
  })

  it('says the last sync failed instead of pretending to sync forever', () => {
    render(<IntegrationsDisabledCard status={{ ...keyed, apps_cached: 0, last_sync: null, sync_status: 'failed' }} />)
    expect(screen.getByTestId('integrations-sync-failed')).toBeInTheDocument()
    expect(screen.getByText(CATALOGUE_SYNC_FAILED_TITLE)).toBeInTheDocument()
    expect(screen.getByTestId('integrations-sync-failed').textContent).not.toContain('Reason:')
  })

  it('names the reason when Composio rejected the key, so Sync is not pressed again blind', () => {
    render(
      <IntegrationsDisabledCard
        status={{
          ...keyed,
          apps_cached: 0,
          last_sync: null,
          sync_status: 'failed',
          sync_error: 'Composio rejected the API key. Check COMPOSIO_KEY.',
        }}
      />,
    )
    const card = screen.getByTestId('integrations-sync-failed')
    expect(card.textContent).toContain('Reason: Composio rejected the API key. Check COMPOSIO_KEY.')
  })

  it('renders nothing on Enterprise installs where Composio is disabled by edition (#1813)', () => {
    const { container } = render(
      <IntegrationsDisabledCard
        status={{
          ...noKey,
          edition_disabled: true,
          partner_tools_enabled: false,
          reason: 'Composio is disabled on this install (calls_composio is off).',
        }}
      />,
    )
    expect(container).toBeEmptyDOMElement()
    expect(screen.queryByTestId('integrations-disabled')).not.toBeInTheDocument()
  })

  it('omits Custom Connectors from the local no-key copy when partner_tools_enabled is false (#1816)', () => {
    render(<IntegrationsDisabledCard status={{ ...noKey, edition_disabled: false, partner_tools_enabled: false }} />)
    const text = screen.getByTestId('integrations-disabled').textContent || ''
    expect(text).toContain('Remote MCP servers and Coding Sandboxes below')
    expect(text).not.toContain('Custom Connectors')
  })

  it('hides .env, docker compose, and Composio vendor details in SaaS edition across all states', () => {
    edition.local = false
    edition.saas = true
    render(<IntegrationsDisabledCard status={noKey} />)
    const disabledText = screen.getByTestId('integrations-disabled').textContent || ''
    expect(disabledText).not.toContain('docker compose')
    expect(disabledText).not.toContain('.env')
    expect(disabledText).not.toContain('COMPOSIO')
    expect(disabledText).not.toContain('Composio')
    expect(disabledText).toContain('Managed app integrations are currently unavailable')
    cleanup()

    render(
      <IntegrationsDisabledCard
        status={{ ...keyed, apps_cached: 0, last_sync: null, sync_status: 'failed', sync_error: 'Check COMPOSIO_KEY' }}
      />,
    )
    const failedText = screen.getByTestId('integrations-sync-failed').textContent || ''
    expect(failedText).not.toContain('COMPOSIO')
    expect(failedText).not.toContain('restart the backend')
    cleanup()

    render(<IntegrationsDisabledCard status={{ ...keyed, apps_cached: 0, last_sync: null, sync_status: 'running' }} />)
    const syncingText = screen.getByTestId('integrations-syncing').textContent || ''
    expect(syncingText).not.toContain('Composio')
  })

  it('keeps self-hosted operator instructions on non-SaaS self-hosted installs (e.g. enterprise with Composio enabled)', () => {
    edition.local = false
    edition.saas = false
    render(<IntegrationsDisabledCard status={noKey} />)
    const text = screen.getByTestId('integrations-disabled').textContent || ''
    expect(text).toContain('COMPOSIO_KEY')
  })
})

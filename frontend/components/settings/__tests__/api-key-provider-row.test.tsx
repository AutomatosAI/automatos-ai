/**
 * Issue #830 — a key that failed save-time validation is stored
 * `is_active=false` and never resolves, but the "Your API Keys" list used
 * to render it exactly like a healthy one: a masked key and no indication
 * anything was wrong. This row must mark it Inactive and keep the existing
 * Test action (`POST /api/keys/{id}/test`) reachable.
 */
import { describe, it, expect, vi } from 'vitest'
import { fireEvent, render, screen } from '@testing-library/react'

// PRD-285: the "Models" dialog has its own test (own-server/__tests__); here only where it shows.
vi.mock('../own-server/own-server-models-dialog', () => ({
  OwnServerModelsDialog: () => <button type="button">Models</button>,
}))

import { ApiKeyProviderRow } from '../ApiKeyProviderRow'
import type { ApiKeyOut } from '../api-keys-types'

const PROVIDER = { value: 'openai', label: 'OpenAI' }

function key(overrides: Partial<ApiKeyOut> = {}): ApiKeyOut {
  return {
    id: 1,
    provider: 'openai',
    display_name: null,
    masked_key: 'sk-ab...cd12',
    is_active: true,
    last_used_at: null,
    usage_count: 0,
    created_at: '2026-10-05T00:00:00Z',
    validation: null,
    ...overrides,
  }
}

function renderRow(keys: ApiKeyOut[], onTest = vi.fn()) {
  render(
    <ApiKeyProviderRow
      provider={PROVIDER}
      keys={keys}
      byokOn={false}
      hasPlatformKey={false}
      testingKeyId={null}
      onToggleByok={vi.fn()}
      onTest={onTest}
      onDelete={vi.fn()}
    />,
  )
  return { onTest }
}

describe('ApiKeyProviderRow (issue #830)', () => {
  it('marks a key that failed validation as Inactive and keeps Test reachable', () => {
    const inactiveKey = key({ id: 7, is_active: false })
    const { onTest } = renderRow([inactiveKey])

    expect(screen.getByTestId('key-inactive-openai')).toHaveTextContent('Inactive')
    expect(screen.getByText('No key available')).toBeInTheDocument() // never trusted — no active source

    const testButton = screen.getByTitle('Test key')
    expect(testButton).not.toBeDisabled()
    fireEvent.click(testButton)
    expect(onTest).toHaveBeenCalledWith(7)
  })

  it('shows no Inactive badge for a healthy, active key', () => {
    renderRow([key({ id: 9, is_active: true })])

    expect(screen.queryByTestId('key-inactive-openai')).not.toBeInTheDocument()
    expect(screen.getByTitle('Test key')).not.toBeDisabled()
  })

  it('disables Test only while that specific key is being tested', () => {
    render(
      <ApiKeyProviderRow
        provider={PROVIDER}
        keys={[key({ id: 3 })]}
        byokOn={false}
        hasPlatformKey={false}
        testingKeyId={3}
        onToggleByok={vi.fn()}
        onTest={vi.fn()}
        onDelete={vi.fn()}
      />,
    )

    expect(screen.getByTitle('Test key')).toBeDisabled()
  })
})

describe('ApiKeyProviderRow: your own model server (PRD-285)', () => {
  const OWN_SERVER = { value: 'own_server', label: 'Your own model server' }

  function renderFor(provider: typeof PROVIDER, keys: ApiKeyOut[]) {
    render(
      <ApiKeyProviderRow
        provider={provider}
        keys={keys}
        byokOn={false}
        hasPlatformKey={false}
        testingKeyId={null}
        onToggleByok={vi.fn()}
        onTest={vi.fn()}
        onDelete={vi.fn()}
      />,
    )
  }

  it('shows "No key" for a key saved with no key, and a Models button on its row', () => {
    renderFor(OWN_SERVER, [key({ provider: 'own_server', masked_key: '' })])

    expect(screen.getByTestId('key-none-own_server')).toHaveTextContent('No key')
    expect(screen.getByRole('button', { name: 'Models' })).toBeInTheDocument()
  })

  it('shows the masked key, and no "No key" or Models button, for any other provider', () => {
    renderFor(PROVIDER, [key({ masked_key: 'sk-ab...cd12' })])

    expect(screen.getByText('sk-ab...cd12')).toBeInTheDocument()
    expect(screen.queryByTestId('key-none-openai')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Models' })).toBeNull()
  })

  it('offers Models only once a key is saved', () => {
    renderFor(OWN_SERVER, [])

    expect(screen.queryByRole('button', { name: 'Models' })).toBeNull()
  })
})

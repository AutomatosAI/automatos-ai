/**
 * PRD-287 US-302 — the key form, taken out of the Add API Key dialog so the model popup's
 * "Add a key" draws the same form. Given a provider, it draws no provider select and saves the key
 * for that provider; `onSaved` runs only for a key that did not fail its check.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import React from 'react'

const postMock = vi.hoisted(() => vi.fn())
const toastError = vi.hoisted(() => vi.fn())
const toastSuccess = vi.hoisted(() => vi.fn())

vi.mock('@/lib/api-client', () => ({
  apiClient: {
    get: () => Promise.reject(new Error('not used in this test')),
    post: (path: string, body: unknown) => postMock(path, body),
  },
}))
vi.mock('sonner', () => ({ toast: { success: toastSuccess, error: toastError } }))

import { ApiKeyForm } from '../api-key-form'

function saved(valid: boolean) {
  return {
    id: 7, provider: 'openai', display_name: null, masked_key: 'sk-...0001', is_active: valid,
    last_used_at: null, usage_count: 0, created_at: '2026-12-02T00:00:00Z',
    validation: { valid, message: valid ? 'API key is valid' : 'Invalid key', tested_at: '2026-12-02T00:00:00Z' },
  }
}

function renderForm(onSaved: () => void) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <ApiKeyForm fixedProvider="openai" onSaved={onSaved} onCancel={vi.fn()} />
    </QueryClientProvider>,
  )
}

describe('ApiKeyForm for a provider chosen for the person', () => {
  beforeEach(() => {
    postMock.mockReset()
    toastError.mockReset()
    toastSuccess.mockReset()
  })
  afterEach(cleanup)

  it('draws no provider select and saves the key for that provider', async () => {
    postMock.mockResolvedValue(saved(true))
    const onSaved = vi.fn()
    renderForm(onSaved)

    expect(screen.queryByText('Provider')).not.toBeInTheDocument()
    fireEvent.change(screen.getByLabelText('API Key'), { target: { value: 'sk-good-key' } })
    fireEvent.click(screen.getByRole('button', { name: /^add key$/i }))

    await waitFor(() => expect(onSaved).toHaveBeenCalledTimes(1))
    expect(postMock).toHaveBeenCalledWith('/api/keys', { provider: 'openai', api_key: 'sk-good-key', display_name: '' })
    expect(toastSuccess).toHaveBeenCalledWith('API key added successfully')
  })

  it('toasts a failed request, as it always has', async () => {
    postMock.mockRejectedValue(new Error('Only an owner or admin can add a key.'))
    renderForm(vi.fn())

    fireEvent.change(screen.getByLabelText('API Key'), { target: { value: 'sk-any-key' } })
    fireEvent.click(screen.getByRole('button', { name: /^add key$/i }))

    await waitFor(() => expect(toastError).toHaveBeenCalledWith('Failed to add key: Only an owner or admin can add a key.'))
  })

  it('does not call onSaved for a key that failed its check', async () => {
    postMock.mockResolvedValue(saved(false))
    const onSaved = vi.fn()
    renderForm(onSaved)

    fireEvent.change(screen.getByLabelText('API Key'), { target: { value: 'sk-bad-key' } })
    fireEvent.click(screen.getByRole('button', { name: /^add key$/i }))

    await waitFor(() => expect(toastError).toHaveBeenCalledWith('Key saved but failed validation: Invalid key'))
    expect(onSaved).not.toHaveBeenCalled()
    expect(screen.getByLabelText('API Key')).toHaveValue('sk-bad-key')
  })
})

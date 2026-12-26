/**
 * PRD-287 US-302 — the key form the model popup's "Add a key" draws, for the provider it names: it draws
 * no provider select and saves the key for that provider; `onSaved` runs only for a key that did not fail
 * its check; a key is required where the provider's key is not optional. Issue #873 and 9 Oct 2026: the
 * fields some keys carry (Azure's endpoint, an organization-level Anthropic key's workspace) are asked for
 * and sent only for those providers. The registry is the static fallback (the registry read fails here).
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import React from 'react'

const postMock = vi.hoisted(() => vi.fn())
const toastError = vi.hoisted(() => vi.fn())
const toastSuccess = vi.hoisted(() => vi.fn())

vi.mock('@/lib/theme-host/api', async (actual) => ({ ...(await actual<object>()), useStepUp: <T,>(action: T): T => action }))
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

function renderForm(onSaved: () => void, provider = 'openai') {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <ApiKeyForm fixedProvider={provider} onSaved={onSaved} onCancel={vi.fn()} />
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

describe('ApiKeyForm, the fields a key carries', () => {
  beforeEach(() => {
    postMock.mockReset()
    postMock.mockResolvedValue(saved(true))
    toastError.mockReset()
  })
  afterEach(cleanup)

  it('requires a key for a provider whose key is not optional, and sends nothing without one', () => {
    renderForm(vi.fn())
    fireEvent.click(screen.getByRole('button', { name: /^add key$/i }))
    expect(toastError).toHaveBeenCalledWith('Provider and API key are required')
    expect(postMock).not.toHaveBeenCalled()
  })

  it('asks for the Azure endpoint and sends it with the key', async () => {
    renderForm(vi.fn(), 'azure')
    fireEvent.change(screen.getByLabelText('API Key'), { target: { value: 'azure-key-0001' } })
    const endpoint = await screen.findByLabelText('Endpoint')
    expect(endpoint).toHaveAttribute('placeholder', 'https://<resource>.openai.azure.com')
    fireEvent.change(endpoint, { target: { value: ' https://contoso.openai.azure.com ' } })
    fireEvent.click(screen.getByRole('button', { name: /^add key$/i }))

    await waitFor(() => expect(postMock).toHaveBeenCalled())
    expect(postMock).toHaveBeenCalledWith('/api/keys', {
      provider: 'azure', api_key: 'azure-key-0001', display_name: '', base_url: 'https://contoso.openai.azure.com',
    })
  })

  it('shows no endpoint or workspace field and sends neither for a provider with a fixed address', async () => {
    renderForm(vi.fn())
    fireEvent.change(screen.getByLabelText('API Key'), { target: { value: 'sk-good-key' } })
    expect(screen.queryByLabelText('Endpoint')).not.toBeInTheDocument()
    expect(screen.queryByLabelText('Workspace ID')).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /^add key$/i }))

    await waitFor(() => expect(postMock).toHaveBeenCalled())
    expect(postMock.mock.calls[0][1]).not.toHaveProperty('base_url', expect.anything())
    expect(postMock.mock.calls[0][1]).not.toHaveProperty('workspace_id', expect.anything())
  })

  it('asks an organization-level Anthropic key for its workspace ID and sends it with the key', async () => {
    renderForm(vi.fn(), 'anthropic')
    fireEvent.change(screen.getByLabelText('API Key'), { target: { value: 'sk-ant-org-key' } })
    const workspace = await screen.findByLabelText('Workspace ID')
    expect(workspace.getAttribute('placeholder')).toContain('wrkspc_')
    fireEvent.change(workspace, { target: { value: ' wrkspc_01ABCdef ' } })
    fireEvent.click(screen.getByRole('button', { name: /^add key$/i }))

    await waitFor(() => expect(postMock).toHaveBeenCalled())
    expect(postMock.mock.calls[0][1]).toMatchObject({
      provider: 'anthropic', api_key: 'sk-ant-org-key', workspace_id: 'wrkspc_01ABCdef',
    })
  })
})

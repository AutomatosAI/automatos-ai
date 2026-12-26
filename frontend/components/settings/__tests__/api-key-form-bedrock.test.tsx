/**
 * #1173 — the key form for AWS Bedrock shows an optional Region text input (never a URL input or
 * public-HTTPS note) and submits the typed region as `base_url`.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import React from 'react'

const postMock = vi.hoisted(() => vi.fn())
const toastError = vi.hoisted(() => vi.fn())
const registryPayload = vi.hoisted(() => ({
  edition: 'saas',
  providers: [
    {
      slug: 'bedrock',
      label: 'AWS Bedrock',
      kind: 'direct',
      chat: true,
      embeddings: true,
      byok: true,
      platform_key: true,
      hosts_vendor_models: false,
      free: false,
      key_placeholder: 'Paste your API key',
      docs_url: null,
      terms_note: null,
      rate_limit_note: null,
      endpoint_placeholder: 'eu-west-1',
      endpoint_form: 'aws_region',
      endpoint_note: null,
    },
  ],
}))

vi.mock('@/lib/theme-host/api', async (actual) => ({ ...(await actual<object>()), useStepUp: <T,>(action: T): T => action }))
vi.mock('@/lib/api-client', () => ({
  apiClient: {
    get: (path: string) =>
      path === '/api/keys/providers' ? Promise.resolve(registryPayload) : Promise.reject(new Error(`unexpected ${path}`)),
    post: (path: string, body: unknown) => postMock(path, body),
  },
}))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: toastError } }))

import { resetProviderRegistryCache } from '@/hooks/use-provider-registry'
import { ApiKeyForm } from '../api-key-form'

function renderForm() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <ApiKeyForm fixedProvider="bedrock" onSaved={vi.fn()} onCancel={vi.fn()} />
    </QueryClientProvider>,
  )
}

beforeEach(() => {
  resetProviderRegistryCache()
  postMock.mockResolvedValue({
    id: 9, provider: 'bedrock', display_name: null, masked_key: 'ABSK****', is_active: true, last_used_at: null,
    usage_count: 0, created_at: '2026-12-22T00:00:00Z', base_url: 'eu-west-1',
    validation: { valid: true, message: 'No live check available.', tested_at: '2026-12-22T00:00:00Z' },
  })
})

afterEach(() => {
  cleanup()
  postMock.mockReset()
  toastError.mockReset()
})

describe('ApiKeyForm: AWS Bedrock region (#1173)', () => {
  it('renders an optional Region text input with eu-west-1 placeholder and submits it as base_url', async () => {
    renderForm()

    const region = await screen.findByLabelText('Region (optional)')
    expect(region).toHaveAttribute('type', 'text')
    expect(region).toHaveAttribute('placeholder', 'eu-west-1')
    expect(screen.queryByTestId('endpoint-note')).toBeNull()

    fireEvent.change(screen.getByLabelText('API Key'), { target: { value: 'ABSK-example' } })
    fireEvent.change(region, { target: { value: ' eu-west-1 ' } })
    fireEvent.click(screen.getByRole('button', { name: /^add key$/i }))

    await waitFor(() => expect(postMock).toHaveBeenCalled())
    expect(toastError).not.toHaveBeenCalled()
    expect(postMock).toHaveBeenCalledWith('/api/keys', {
      provider: 'bedrock', api_key: 'ABSK-example', display_name: '', base_url: 'eu-west-1',
    })
  })
})

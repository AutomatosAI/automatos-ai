/**
 * PRD-287 §4.5 — Replace opens the key form with the old key's own endpoint, so a key whose provider needs
 * one (Azure) is not asked for it again; the person may still change it.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), delete: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))

import type { ApiKeyOut } from '../../api-keys-types'
import { ReplaceKeyDialog } from '../replace-key-dialog'
import { REPLACE_SUBMIT } from '../models-copy'

const ENDPOINT = 'https://example-resource.openai.azure.com'
const OLD: ApiKeyOut = {
  id: 2, provider: 'azure', display_name: null, masked_key: 'az-...0002', is_active: true, last_used_at: null,
  usage_count: 0, created_at: '2026-12-01T00:00:00Z', validation: null, base_url: ENDPOINT,
}
const AZURE = { value: 'azure', label: 'Azure OpenAI' }

function renderDialog(keys: ApiKeyOut[]) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return render(<ReplaceKeyDialog target={{ provider: AZURE, keys }} onClose={vi.fn()} />, { wrapper })
}

beforeEach(() => {
  Object.values(api).forEach((fn) => fn.mockReset())
  api.get.mockRejectedValue(new Error('the registry falls back to its static list'))
  api.delete.mockResolvedValue(undefined)
})

afterEach(cleanup)

describe('Replace', () => {
  it('starts with the old key’s endpoint and sends it with the new key', async () => {
    api.post.mockResolvedValue({ ...OLD, id: 3, validation: { valid: true, message: 'ok', tested_at: null } })
    renderDialog([OLD])

    expect(screen.getByDisplayValue(ENDPOINT)).toBeInTheDocument()
    fireEvent.change(screen.getByLabelText('API Key'), { target: { value: 'az-new-key' } })
    fireEvent.click(screen.getByRole('button', { name: REPLACE_SUBMIT }))

    await waitFor(() => expect(api.post).toHaveBeenCalledWith('/api/keys', {
      provider: 'azure', api_key: 'az-new-key', display_name: '', base_url: ENDPOINT,
    }))
  })

  it('lets the person change the endpoint', async () => {
    api.post.mockResolvedValue({ ...OLD, id: 3, validation: { valid: true, message: 'ok', tested_at: null } })
    renderDialog([OLD])

    fireEvent.change(screen.getByDisplayValue(ENDPOINT), { target: { value: 'https://other-resource.openai.azure.com' } })
    fireEvent.change(screen.getByLabelText('API Key'), { target: { value: 'az-new-key' } })
    fireEvent.click(screen.getByRole('button', { name: REPLACE_SUBMIT }))

    await waitFor(() => expect(api.post).toHaveBeenCalledWith('/api/keys', expect.objectContaining({
      base_url: 'https://other-resource.openai.azure.com',
    })))
  })

  it('starts empty for a key that has no endpoint', () => {
    renderDialog([{ ...OLD, base_url: null }])

    expect(screen.queryByDisplayValue(ENDPOINT)).toBeNull()
  })
})

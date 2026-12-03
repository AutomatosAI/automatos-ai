/**
 * PRD-287 US-408 (D15) — a server key's allowed models get a screen: the create-key form offers the
 * several-at-once form for a server key, and Create Key sends the list as `model_allow_list` with
 * `POST /api/api-keys`. A public key, or a server key with none chosen, sends none.
 *
 * No route reads or changes a key's list once the key is made (`GET /api/api-keys` does not return it,
 * and there is no update route), so the list is set here only. The several-at-once form is a stand-in
 * (it has its own tests in components/models): it adds one model. Step-up is a pass-through.
 */
import React from 'react'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ post: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('@/lib/theme-host/api', () => ({
  useStepUp: (action: (...args: unknown[]) => unknown) => action,
  themeErrorMessage: (error: unknown) => (error instanceof Error ? error.message : String(error)),
}))
vi.mock('@/components/models/model-multi-picker', () => ({
  ModelMultiPicker: ({ value, onChange }: {
    value: { model_id: string; provider: string }[]
    onChange: (routes: { model_id: string; provider: string }[]) => void
  }) => (
    <button type="button" data-testid="multi-picker" onClick={() => onChange([...value, { model_id: 'gpt-x', provider: 'openrouter' }])}>
      pick
    </button>
  ),
}))

type WrapperProps = { children?: React.ReactNode }
vi.mock('@/components/ui/select', () => ({
  Select: ({ value, onValueChange, children }: WrapperProps & { value: string; onValueChange: (v: string) => void }) => (
    <select value={value} onChange={(e) => onValueChange(e.target.value)}>
      {children}
    </select>
  ),
  SelectTrigger: ({ children }: WrapperProps) => <>{children}</>,
  SelectValue: () => null,
  SelectContent: ({ children }: WrapperProps) => <>{children}</>,
  SelectItem: ({ value, children }: WrapperProps & { value: string }) => <option value={value}>{children}</option>,
}))

import { buildCreatePayload } from '@/components/settings/api-keys/create-key-payload'
import { CreateKeyDialog } from '@/components/settings/api-keys/create-key-dialog'
import { KEY_MODELS_LABEL } from '@/components/settings/api-keys/create-key-fields'
import type { CreateKeyFormValues, Permission } from '@/components/settings/api-keys/api-key-types'

const CHOSEN = [{ provider: 'openrouter', model_id: 'gpt-x' }]

function values(changes: Partial<CreateKeyFormValues>): CreateKeyFormValues {
  return {
    formName: 'Backend', formKeyType: 'server', formPermissions: new Set<Permission>(['chat']), formDomains: 'example.com',
    formRateLimit: '', formExpiry: 'none', formModelAllowList: [], ...changes,
  }
}

beforeEach(() => {
  vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} })
  api.post.mockReset()
  api.post.mockResolvedValue({ id: 'k1', name: 'Backend', key: 'shown-once', key_type: 'server', permissions: ['chat'], created_at: null })
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('a server key’s allowed models', () => {
  it('Create Key sends the chosen list with POST /api/api-keys', async () => {
    render(<CreateKeyDialog open setOpen={vi.fn()} onCreated={vi.fn()} refresh={vi.fn().mockResolvedValue(undefined)} />)
    fireEvent.change(screen.getByLabelText(/^Name/), { target: { value: 'Backend' } })
    fireEvent.click(screen.getByLabelText('Chat'))
    expect(screen.getByRole('group', { name: KEY_MODELS_LABEL })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Choose models' }))
    fireEvent.click(await screen.findByTestId('multi-picker'))
    fireEvent.click(screen.getByRole('button', { name: 'Create Key' }))
    await waitFor(() => expect(api.post).toHaveBeenCalledWith('/api/api-keys', expect.objectContaining({
      key_type: 'server', model_allow_list: CHOSEN,
    })))
  })

  it('a public key offers no list', () => {
    render(<CreateKeyDialog open setOpen={vi.fn()} onCreated={vi.fn()} refresh={vi.fn().mockResolvedValue(undefined)} />)
    fireEvent.change(screen.getAllByRole('combobox')[0], { target: { value: 'public' } })
    expect(screen.queryByRole('group', { name: KEY_MODELS_LABEL })).toBeNull()
  })

  it('the body carries the list for a server key only, and only when one is chosen', () => {
    expect(buildCreatePayload(values({ formModelAllowList: CHOSEN })).model_allow_list).toEqual(CHOSEN)
    expect(buildCreatePayload(values({}))).not.toHaveProperty('model_allow_list')
    expect(buildCreatePayload(values({ formKeyType: 'public', formModelAllowList: CHOSEN }))).not.toHaveProperty('model_allow_list')
  })
})

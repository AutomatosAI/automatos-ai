/**
 * PRD-287 US-304 — Replace deletes the old key only after the new one passes. `POST /api/keys` answers 201
 * for a key that fails its check too (stored inactive, the outcome in `validation`), so the screen decides
 * from `validation.valid`: a new key that fails is deleted and the old one kept; one that passes stays and
 * the old one goes. A refused save deletes nothing.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ post: vi.fn(), delete: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import type { AddKeyPayload, ApiKeyOut } from '../../api-keys-types'
import { replaceKey } from '../use-replace-key'

const OLD: ApiKeyOut = {
  id: 1, provider: 'anthropic', display_name: null, masked_key: 'sk-...0001', is_active: true, last_used_at: null,
  usage_count: 3, created_at: '2026-11-01T00:00:00Z', validation: null,
}
const PAYLOAD: AddKeyPayload = { provider: 'anthropic', api_key: 'sk-test-new', display_name: '' }

function saved(valid: boolean, message = 'API key is valid') {
  return { ...OLD, id: 2, masked_key: 'sk-...0002', is_active: valid, validation: { valid, message, tested_at: '2026-12-03T00:00:00Z' } }
}

beforeEach(() => {
  api.post.mockReset()
  api.delete.mockReset()
  api.delete.mockResolvedValue(undefined)
})

describe('Replace', () => {
  it('keeps the old key when the new one fails, removing only the new row, in the provider’s words', async () => {
    api.post.mockResolvedValue(saved(false, 'Invalid API key'))

    const result = await replaceKey({ payload: PAYLOAD, oldKeys: [OLD] })

    expect(result).toEqual({ replaced: false, message: 'Invalid API key' })
    expect(api.post).toHaveBeenCalledWith('/api/keys', PAYLOAD)
    expect(api.delete).toHaveBeenCalledTimes(1)
    expect(api.delete).toHaveBeenCalledWith('/api/keys/2')
  })

  it('removes the old key once the new one passes', async () => {
    api.post.mockResolvedValue(saved(true))

    const result = await replaceKey({ payload: PAYLOAD, oldKeys: [OLD] })

    expect(result.replaced).toBe(true)
    expect(api.delete).toHaveBeenCalledTimes(1)
    expect(api.delete).toHaveBeenCalledWith('/api/keys/1')
  })

  it('deletes nothing when the save itself is refused', async () => {
    api.post.mockRejectedValue(new Error('Paste a key first.'))

    await expect(replaceKey({ payload: PAYLOAD, oldKeys: [OLD] })).rejects.toThrow('Paste a key first.')
    expect(api.delete).not.toHaveBeenCalled()
  })

  it('says so when the new key works but the old one could not be deleted', async () => {
    api.post.mockResolvedValue(saved(true))
    api.delete.mockRejectedValue(new Error('Not found'))

    await expect(replaceKey({ payload: PAYLOAD, oldKeys: [OLD] })).rejects.toThrow(/the old key could not be deleted: Not found/)
  })
})

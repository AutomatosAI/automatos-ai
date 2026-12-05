/**
 * The order patterns sync's start request: the window chosen is always sent, so "All time" (`days=0`) reaches the
 * server as all time rather than falling back to the server's 90 days.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest'

const post = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ apiClient: { post, get: vi.fn() } }))

import { startShopifyOrdersSync } from '../api'

beforeEach(() => {
  post.mockReset()
  post.mockResolvedValue({ status: 'running' })
})

function sentParams(): URLSearchParams {
  const path = post.mock.calls[0][0] as string
  return new URLSearchParams(path.split('?')[1])
}

describe('startShopifyOrdersSync', () => {
  it('sends days=0 for all time', async () => {
    await startShopifyOrdersSync('w1', { days: 0, minSupport: 3 })
    expect(post.mock.calls[0][0]).toMatch(/^\/api\/shopify\/sync\/orders\/start\?/)
    expect(sentParams().get('days')).toBe('0')
    expect(sentParams().get('min_support')).toBe('3')
  })

  it('sends a set window as it is', async () => {
    await startShopifyOrdersSync('w1', { days: 180, minSupport: 2 })
    expect(sentParams().get('days')).toBe('180')
    expect(sentParams().get('workspace_id')).toBe('w1')
  })

  it('leaves the window to the server when none is given', async () => {
    await startShopifyOrdersSync('w1')
    expect(sentParams().has('days')).toBe(false)
    expect(sentParams().has('min_support')).toBe(false)
  })
})

/**
 * PRD-284 US-302 — `useModelPolicy()`: a failed read (a 401 before sign-in settles) is never cached, so the
 * next mount reads the policy again.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen, waitFor } from '@testing-library/react'

const api = vi.hoisted(() => ({ get: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import { resetModelPolicyCache, useModelPolicy } from '@/hooks/use-model-policy'
import type { ModelPolicy } from '@/lib/api/model-policy'

const LOCKED_BEDROCK_POLICY: ModelPolicy = {
  locked: true,
  provider: 'bedrock',
  allowed_models: ['amazon.nova-lite-v1:0'],
  default_model: 'amazon.nova-lite-v1:0',
  system_model: 'amazon.nova-lite-v1:0',
  embedding_model: 'amazon.titan-embed-text-v2:0',
}

function PolicyProbe() {
  const policy = useModelPolicy()
  return <span data-testid="policy-state">{policy.locked ? `locked:${policy.provider}` : 'unlocked'}</span>
}

beforeEach(() => {
  api.get.mockReset()
  resetModelPolicyCache()
})
afterEach(cleanup)

describe('useModelPolicy() retry without cache poisoning', () => {
  it('retries on a subsequent mount after a transient pre-auth 401 failure', async () => {
    api.get
      .mockRejectedValueOnce(new Error('401 Unauthorized'))
      .mockResolvedValueOnce(LOCKED_BEDROCK_POLICY)

    const first = render(<PolicyProbe />)
    await waitFor(() => expect(api.get).toHaveBeenCalledTimes(1))
    expect(screen.getByTestId('policy-state')).toHaveTextContent('unlocked')
    first.unmount()

    render(<PolicyProbe />)
    await waitFor(() => expect(screen.getByTestId('policy-state')).toHaveTextContent('locked:bedrock'))
    expect(api.get).toHaveBeenCalledTimes(2)
  })
})

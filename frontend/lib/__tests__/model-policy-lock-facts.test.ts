// PRD-293 US-216: the model policy client keeps why each control on Settings → Models is locked, and whether a
// workspace may hold model keys of its own, locked or not (lib/api/model-policy.ts). An answer without them parses
// exactly as before.
import { afterEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: { get: api.get } }))

import {
  MODEL_POLICY_CONTROLS,
  MODEL_POLICY_PATH,
  UNLOCKED_MODEL_POLICY,
  getModelPolicy,
  type ModelPolicyControl,
  type ModelPolicyControlLock,
} from '@/lib/api/model-policy'

const OPEN: ModelPolicyControlLock = { locked: false, reason: null }
const KEPT = 'The operator keeps model keys to this install, so a workspace adds no key of its own.'

function controls(locked: Partial<Record<ModelPolicyControl, string>>) {
  return Object.fromEntries(
    MODEL_POLICY_CONTROLS.map((control) => {
      const reason = locked[control]
      return [control, reason ? { locked: true, reason } : OPEN]
    }),
  )
}

const UNLOCKED_ANSWER = {
  locked: false,
  provider: null,
  allowed_models: [],
  default_model: null,
  system_model: null,
  embedding_model: null,
}
const BEDROCK_ANSWER = {
  locked: true,
  provider: 'bedrock',
  allowed_models: ['amazon.nova-lite-v1:0'],
  default_model: 'amazon.nova-lite-v1:0',
  system_model: 'amazon.nova-lite-v1:0',
  embedding_model: 'amazon.titan-embed-text-v2:0',
}

afterEach(() => {
  api.get.mockReset()
})

describe('the lock facts on the model policy', () => {
  it('keeps them on an unlocked install with keys kept to it', async () => {
    const sent = controls({ workspace_keys: KEPT, use_own_key: KEPT })
    api.get.mockResolvedValueOnce({ ...UNLOCKED_ANSWER, workspace_keys_allowed: false, controls: sent })
    const policy = await getModelPolicy()
    expect(api.get).toHaveBeenCalledWith(MODEL_POLICY_PATH)
    expect(policy.locked).toBe(false)
    expect(policy.workspace_keys_allowed).toBe(false)
    expect(policy.controls).toEqual(sent)
  })

  it('keeps them under a lock, each with its reason', async () => {
    const sent = controls({ provider: 'The operator has locked this install\'s models to AWS Bedrock.' })
    api.get.mockResolvedValueOnce({ ...BEDROCK_ANSWER, workspace_keys_allowed: true, controls: sent })
    const policy = await getModelPolicy()
    expect(policy.locked).toBe(true)
    expect(policy.workspace_keys_allowed).toBe(true)
    expect(policy.controls?.provider).toEqual(sent.provider)
    expect(policy.controls?.model).toEqual(OPEN)
  })

  it('parses an answer without them exactly as before', async () => {
    api.get.mockResolvedValueOnce(UNLOCKED_ANSWER)
    await expect(getModelPolicy()).resolves.toStrictEqual(UNLOCKED_MODEL_POLICY)
    api.get.mockResolvedValueOnce(BEDROCK_ANSWER)
    await expect(getModelPolicy()).resolves.toStrictEqual(BEDROCK_ANSWER)
  })

  it('drops them when a control is missing, rather than guess it open', async () => {
    const sent = controls({})
    delete (sent as Record<string, unknown>).use_own_key
    api.get.mockResolvedValueOnce({ ...UNLOCKED_ANSWER, workspace_keys_allowed: true, controls: sent })
    const policy = await getModelPolicy()
    expect(policy.controls).toBeUndefined()
    expect(policy.workspace_keys_allowed).toBeUndefined()
  })
})

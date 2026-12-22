/**
 * PRD-315 2.12: the platform's default model is asked for once a session is ready, never before.
 *
 * The module asked as it loaded, before the sign-in was ready: the API answered 401, and on a slow
 * connection a signed-in person read "Your session ended".
 */
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: { get: api.get } }))

const ROUTE = { provider: 'a-provider', model_id: 'a-provider/a-model' }

/** A page load's own copy of the module: its cache and its session start empty. */
async function pageLoad() {
  vi.resetModules()
  return import('@/lib/llm-defaults')
}

/** Lets the shared read finish. */
const settled = () => new Promise((resolve) => setTimeout(resolve, 0))

beforeEach(() => {
  api.get.mockReset()
  api.get.mockResolvedValue(ROUTE)
})

describe("the platform's default model waits for a session", () => {
  it('asks nothing while the page loads, or when a form reads it before the session is ready', async () => {
    const { LLM_DEFAULTS, getDefaultModelConfig, primePlatformDefaultRoute } = await pageLoad()

    expect(LLM_DEFAULTS.model_id).toBe('')
    expect(getDefaultModelConfig()).toMatchObject({ provider: '', model_id: '' })
    await primePlatformDefaultRoute()
    await settled()

    expect(api.get).not.toHaveBeenCalled()
  })

  it('asks once when the session is ready, and a new agent then starts on the answer', async () => {
    const { LLM_DEFAULTS, getDefaultModelConfig, setPlatformDefaultSession } = await pageLoad()

    setPlatformDefaultSession(true)
    setPlatformDefaultSession(true)
    expect(LLM_DEFAULTS.model_id).toBe('')
    await settled()

    expect(api.get).toHaveBeenCalledTimes(1)
    expect(api.get).toHaveBeenCalledWith('/api/models/platform-default')
    expect(getDefaultModelConfig()).toMatchObject(ROUTE)
  })

  it('asks again on the next read when the first answer failed', async () => {
    api.get.mockRejectedValueOnce(new Error('the server is starting'))
    const { LLM_DEFAULTS, setPlatformDefaultSession } = await pageLoad()

    setPlatformDefaultSession(true)
    await settled()
    expect(LLM_DEFAULTS.model_id).toBe('')
    await settled()

    expect(LLM_DEFAULTS.model_id).toBe(ROUTE.model_id)
    expect(api.get).toHaveBeenCalledTimes(2)
  })

  it('asks nothing after a sign-out', async () => {
    api.get.mockRejectedValue(new Error('no answer'))
    const { LLM_DEFAULTS, setPlatformDefaultSession } = await pageLoad()
    setPlatformDefaultSession(true)
    await settled()

    setPlatformDefaultSession(false)
    void LLM_DEFAULTS.model_id
    await settled()

    expect(api.get).toHaveBeenCalledTimes(1)
  })
})

/**
 * PRD-293 US-201: the Reset beside "Set here" resets one row. It asks the section's
 * reset route for that row alone, by its category and key, and answers what the
 * server sent.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

import { apiClient } from '@/lib/api-client'
import { resetSetting, type ResetReply } from '@/lib/api/system-settings'

afterEach(() => vi.restoreAllMocks())

const REPLY: ResetReply = {
  message: 'Reset 1 settings to default values',
  settings: [],
}

describe('resetSetting', () => {
  it('POSTs the category and key of the one row to the reset route', async () => {
    const spy = vi.spyOn(apiClient, 'request').mockResolvedValue(REPLY)

    const reply = await resetSetting('api_rate_limiting', 'requests_per_minute')

    expect(spy).toHaveBeenCalledWith('/api/system-settings/reset-to-defaults', {
      method: 'POST',
      params: { category: 'api_rate_limiting', key: 'requests_per_minute' },
    })
    expect(reply).toEqual(REPLY)
  })
})

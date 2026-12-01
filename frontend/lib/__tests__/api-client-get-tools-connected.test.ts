/**
 * PRD-286 W2 — the agent Tools tabs (create-agent-modal, agent-configuration-modal,
 * agent-configuration) read the connected apps through `apiClient.getTools({ status: 'active' })`,
 * which reads `GET /api/tools/connected`. That answer now lists connected apps only, with the apps
 * agents need beside them in `needs_connecting`. Pinned: the tabs get every connected app with the
 * fields they draw (id, name, icon, provider, description) and none of the apps still to connect.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

import { apiClient } from '@/lib/api-client'

const GMAIL = {
  id: 3, app_name: 'GMAIL', status: 'active', connected_at: '2026-11-30T10:00:00+00:00', display_name: 'Gmail',
  description: 'Email by Google.', logo_url: 'https://logos.example/gmail.png', categories: ['Communication'],
  action_count: 12, trigger_count: 2, triggers: [], agents: [{ id: 1, name: 'Writer' }],
}
const UNCACHED = { ...GMAIL, id: null, app_name: 'ACME', display_name: 'ACME', description: null, logo_url: null }
const SLACK_NEEDED = {
  app_name: 'SLACK', display_name: 'Slack', description: 'Team chat.', logo_url: null, categories: [],
  action_count: 30, trigger_count: 0, auth_schemes: ['OAUTH2'], triggers: [], agents: [{ id: 2, name: 'Ops' }],
}
const ANSWER = { apps: [GMAIL, UNCACHED], total: 2, needs_connecting: [SLACK_NEEDED] }

afterEach(() => {
  vi.restoreAllMocks()
})

describe("getTools({ status: 'active' }) over the new GET /api/tools/connected", () => {
  it('lists the connected apps with what the agent Tools tabs draw, and not the apps still to connect', async () => {
    const spy = vi.spyOn(apiClient, 'request').mockResolvedValue(ANSWER as never)

    const result = await apiClient.getTools({ status: 'active', limit: 100 })

    expect(spy).toHaveBeenCalledWith('/api/tools/connected')
    expect(result.data.map((tool: { name: string }) => tool.name)).toEqual(['GMAIL', 'ACME'])
    expect(result.data[0]).toMatchObject({
      id: 3, name: 'GMAIL', icon: GMAIL.logo_url, provider: 'Composio', description: 'Email by Google.', status: 'active',
    })
    expect(result.pagination.total).toBe(2)
  })

  it('gives an app the catalogue has no row for a stable id of its own, so a checkbox can still key on it', async () => {
    vi.spyOn(apiClient, 'request').mockResolvedValue(ANSWER as never)

    const first = await apiClient.getTools({ status: 'active', limit: 100 })
    const again = await apiClient.getTools({ status: 'active', limit: 100 })

    expect(first.data[1].id).toBeLessThan(0)
    expect(again.data[1].id).toBe(first.data[1].id)
    expect(first.data[1].description).toBe('')
  })
})

/**
 * PRD-288 D24 — `apiClient.putModulePackage`: a literal `this.request` path under `/api/modules/{id}/package` (the
 * route-contract check reads only literal first arguments in api-client.ts), PUT, with the body the route takes.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

import { apiClient } from '@/lib/api-client'
import type { ModulePackageBody } from '@/lib/modules/types'

const BODY: ModulePackageBody = {
  manifest: { type: 'module', module: { id: 'automatos.example' } },
  files: { 'records.json': '{}' },
  signature: { key_id: 'key-in-the-test' },
  services_confirmed: true,
}

afterEach(() => {
  vi.restoreAllMocks()
})

describe('putModulePackage', () => {
  it('PUTs the body to the module’s own package path and answers the row', async () => {
    const spy = vi.spyOn(apiClient, 'request').mockResolvedValue({ id: 'automatos.example' } as never)

    await expect(apiClient.putModulePackage('automatos.example', BODY)).resolves.toEqual({ id: 'automatos.example' })

    expect(spy).toHaveBeenCalledTimes(1)
    const [path, init] = spy.mock.calls[0] as [string, RequestInit]
    expect(path).toBe('/api/modules/automatos.example/package')
    expect(init.method).toBe('PUT')
    expect(JSON.parse(init.body as string)).toEqual(BODY)
  })

  it('escapes the id into one path segment', async () => {
    const spy = vi.spyOn(apiClient, 'request').mockResolvedValue({ id: 'x' } as never)
    await apiClient.putModulePackage('a/b', BODY)
    expect(spy.mock.calls[0][0]).toBe('/api/modules/a%2Fb/package')
  })
})

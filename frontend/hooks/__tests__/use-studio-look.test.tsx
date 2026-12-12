/**
 * PRD-301 §4.7, §4.8 — `useStudioLook` and its two writes: the read is GET /api/themes/studio-look; a save that
 * lands reads the look again (so the page repaints); a 422 rejects with the server's sentence and hands the editor
 * its errors, field by field, which clear once a save works.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ getStudioLook: vi.fn(), putMyStudioLook: vi.fn(), putWorkspaceStudioLook: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import { lookState } from '@/lib/studio-look/__tests__/look-fixture'
import type { StudioLookError } from '@/lib/studio-look/contract'
import { STUDIO_LOOK_QUERY_KEY } from '@/lib/studio-look/query-keys'
import { studioLookErrorsOf, useSaveMyStudioLook, useSaveWorkspaceStudioLook, useStudioLook } from '../use-studio-look'

const FAILED: StudioLookError = {
  code: 'contrast', path: 'colours.light.text', message: 'Text on background is hard to read.',
  pair: { foreground: '#999999', background: '#ffffff', ratio: 2.8, needed: 4.5 },
}

function refusal(status: number, body: unknown): Error {
  return Object.assign(new Error('The look does not read.'), { status, body })
}

function wrapperWith(client: QueryClient) {
  return ({ children }: { readonly children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
}

let client: QueryClient

beforeEach(() => {
  Object.values(api).forEach((mock) => mock.mockReset())
  client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => vi.restoreAllMocks())

describe('useStudioLook', () => {
  it('reads GET /api/themes/studio-look under its key', async () => {
    api.getStudioLook.mockResolvedValue(lookState())
    const { result } = renderHook(() => useStudioLook(), { wrapper: wrapperWith(client) })
    await waitFor(() => expect(result.current.data).toEqual(lookState()))
    expect(client.getQueryData(STUDIO_LOOK_QUERY_KEY)).toEqual(lookState())
  })
})

describe('the writes', () => {
  it('a saved personal look reads the look again', async () => {
    api.putMyStudioLook.mockResolvedValue(lookState())
    const invalidate = vi.spyOn(client, 'invalidateQueries')
    const { result } = renderHook(() => useSaveMyStudioLook(), { wrapper: wrapperWith(client) })
    await act(async () => { await result.current.save({ fields: { density: 'compact' }, saved: [] }) })
    expect(api.putMyStudioLook).toHaveBeenCalledWith({ fields: { density: 'compact' }, saved: [] })
    expect(invalidate).toHaveBeenCalledWith({ queryKey: STUDIO_LOOK_QUERY_KEY })
  })

  it('a refused workspace look rejects with the server’s sentence and hands over its errors', async () => {
    api.putWorkspaceStudioLook.mockRejectedValueOnce(refusal(422, { detail: 'The look does not read.', errors: [FAILED] }))
    api.putWorkspaceStudioLook.mockResolvedValueOnce(lookState())
    const { result } = renderHook(() => useSaveWorkspaceStudioLook(), { wrapper: wrapperWith(client) })
    const body = { look: null, locks: { colours: false, fonts: false, shape: false } }
    await act(async () => {
      await expect(result.current.save(body)).rejects.toThrow('The look does not read.')
    })
    await waitFor(() => expect(result.current.errors).toEqual([FAILED]))
    await act(async () => { await result.current.save(body) })
    await waitFor(() => expect(result.current.errors).toEqual([]))
  })
})

describe('studioLookErrorsOf', () => {
  it('reads a 422’s errors at the top of its body or under detail, and nothing else', () => {
    expect(studioLookErrorsOf(refusal(422, { errors: [FAILED, { code: 1 }] }))).toEqual([FAILED])
    expect(studioLookErrorsOf(refusal(422, { detail: { errors: [FAILED] } }))).toEqual([FAILED])
    expect(studioLookErrorsOf(refusal(403, { errors: [FAILED] }))).toEqual([])
    expect(studioLookErrorsOf(new Error('down'))).toEqual([])
  })
})

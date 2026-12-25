/**
 * The Database page keeps its place when the person switches workspace, so its rows must follow: the last workspace's
 * go at once, the new one's are read, and an answer for the last one that comes late is not shown.
 */
import { act, renderHook, waitFor } from '@testing-library/react'
import { toast } from 'sonner'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const request = vi.hoisted(() => vi.fn())
const provided = vi.hoisted(() => ({ context: null as { workspace: { id: string } | null; error: Error | null } | null }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request }, default: { request } }))
vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => provided.context }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))

import { useDatabaseKnowledge } from '@/hooks/use-database-knowledge'

const SOURCES = '/api/knowledge/sources/database/'
const TEMPLATES = '/api/knowledge/sources/database/templates/list'
const source = (id: number, name: string) => ({ id, name, dialect: 'postgresql', status: 'active', credential_id: 1 })

/** Each read of the sources, answered by the test. */
let answers: ((rows: unknown[]) => void)[]

const inWorkspace = (id: string | null) => { provided.context = { workspace: id === null ? null : { id }, error: null } }

beforeEach(() => {
  answers = []
  request.mockReset().mockImplementation((url: string) =>
    url === SOURCES ? new Promise((resolve) => { answers.push(resolve) }) : Promise.resolve([]))
})

describe('the connected databases', () => {
  it('are the new workspace’s after a switch, never the last one’s', async () => {
    inWorkspace('ws-1')
    const { result, rerender } = renderHook(() => useDatabaseKnowledge())
    await act(async () => answers[0]([source(1, 'Sales')]))
    expect(result.current.sources.map(({ name }) => name)).toEqual(['Sales'])

    inWorkspace('ws-2')
    rerender()
    expect(result.current.sources).toEqual([])
    await waitFor(() => expect(answers).toHaveLength(2))
    await act(async () => answers[1]([source(2, 'Stock')]))
    expect(result.current.sources.map(({ name }) => name)).toEqual(['Stock'])
    expect(result.current.loading).toBe(false)
  })

  it('do not come back when the last workspace’s answer is late', async () => {
    inWorkspace('ws-1')
    const { result, rerender } = renderHook(() => useDatabaseKnowledge())
    inWorkspace('ws-2')
    rerender()
    await act(async () => answers[1]([source(2, 'Stock')]))
    await act(async () => answers[0]([source(1, 'Sales')]))
    expect(result.current.sources.map(({ name }) => name)).toEqual(['Stock'])
  })

  it('leave no error behind when the last workspace’s templates fail late', async () => {
    const failures: ((error: Error) => void)[] = []
    request.mockImplementation((url: string) =>
      url === TEMPLATES ? new Promise((_resolve, reject) => { failures.push(reject) }) : Promise.resolve([]))
    vi.mocked(toast.error).mockClear()
    inWorkspace('ws-1')
    const { rerender } = renderHook(() => useDatabaseKnowledge())
    inWorkspace('ws-2')
    rerender()
    expect(failures).toHaveLength(2)

    await act(async () => failures[0](new Error('ws-1 is gone')))
    expect(toast.error).not.toHaveBeenCalled()
    await act(async () => failures[1](new Error('Templates are down')))
    expect(toast.error).toHaveBeenCalledWith('Templates are down')
  })

  it('are read once, when the workspace is known', async () => {
    inWorkspace(null)
    const { result, rerender } = renderHook(() => useDatabaseKnowledge())
    expect(result.current.loading).toBe(true)
    expect(request).not.toHaveBeenCalled()

    inWorkspace('ws-1')
    rerender()
    expect(answers).toHaveLength(1)
    await act(async () => answers[0]([]))
    expect(result.current.loading).toBe(false)
  })
})

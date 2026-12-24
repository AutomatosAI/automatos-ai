/** A bug report filed without its screenshot says so; one that is missing nothing is confirmed as before. */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const { post, toast } = vi.hoisted(() => ({
  post: vi.fn(),
  toast: { success: vi.fn(), warning: vi.fn(), error: vi.fn() },
}))
vi.mock('@/lib/api-client', () => ({ default: { post } }))
vi.mock('sonner', () => ({ toast }))

import { useSubmitBugReport } from '@/hooks/use-bug-report-api'

async function submit(answer: object) {
  post.mockResolvedValueOnce(answer)
  const client = new QueryClient()
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  const { result } = renderHook(() => useSubmitBugReport(), { wrapper })
  act(() => {
    result.current.mutate({ title: 'Broken', description: 'It broke', severity: 'Minor', category: 'Other', context: {} })
  })
  await waitFor(() => expect(result.current.isSuccess).toBe(true))
}

describe('useSubmitBugReport', () => {
  beforeEach(() => vi.clearAllMocks())

  it('says when the report was filed without its screenshot', async () => {
    const message = 'Bug report created: BUG-7. The screenshot could not be attached.'
    await submit({ success: true, jira_key: 'BUG-7', message, screenshot_attached: false })
    expect(toast.warning).toHaveBeenCalledWith(message, expect.anything())
    expect(toast.success).not.toHaveBeenCalled()
  })

  it.each([true, null])('confirms a report that is missing nothing (%s)', async (screenshot_attached) => {
    await submit({ success: true, jira_key: 'BUG-7', message: 'Bug report created: BUG-7', screenshot_attached })
    expect(toast.success).toHaveBeenCalledWith('Bug report created: BUG-7')
    expect(toast.warning).not.toHaveBeenCalled()
  })
})

/** The time beside a task's clock is how long it ran, not how long ago it began. */
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'

vi.mock('@/components/ui/scroll-area', () => ({ ScrollArea: ({ children }: { children: ReactNode }) => <div>{children}</div> }))

import { TaskInspector } from '../task-inspector'
import type { TaskResponse } from '@/types/missions'

const task = (over: Partial<TaskResponse>): TaskResponse => ({
  id: 't-1', title: 'Read the brief', description: null, task_type: null, sequence_number: 1, agent_role: null,
  state: 'verified', state_type: 'terminal', assigned_agent_id: null, attempt_number: 1, tokens_used: 10,
  estimated_tokens: 10, complexity: null, parallel_group: null, failure_reason_code: null, failure_detail: null,
  output_excerpt: null, output: null, started_at: '2026-01-05T10:00:00Z', completed_at: '2026-01-05T10:02:00Z',
  created_at: null, ...over,
})

afterEach(cleanup)

describe('the task inspector', () => {
  it('shows how long a finished task ran, however long ago that was', () => {
    render(<TaskInspector task={task({})} onClose={() => {}} />)
    expect(screen.getByText('2 minutes')).toBeInTheDocument()
  })

  it('says a task that has not finished is in progress', () => {
    render(<TaskInspector task={task({ state: 'running', completed_at: null })} onClose={() => {}} />)
    expect(screen.getByText('In progress')).toBeInTheDocument()
  })
})

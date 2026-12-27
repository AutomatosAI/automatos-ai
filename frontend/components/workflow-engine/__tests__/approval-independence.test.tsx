/** Track A (IDEA-050): visual editor independent-approver checkbox, org lock, and solo-workspace warnings. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, waitFor } from '@testing-library/react'

const page = vi.hoisted(() => ({ search: '', push: vi.fn(), request: vi.fn(), canAct: true }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: page.push, replace: page.push }), useSearchParams: () => new URLSearchParams(page.search) }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request: page.request } }))
vi.mock('@/components/command-center/use-can-act', () => ({ useCanAct: () => page.canAct }))

import { EditValues } from '../edit-values'
import { WorkflowsTab } from '../workflows-tab'
import { DRAFT, show, WORKFLOW } from './stand-ins'

let answers: Record<string, unknown>

beforeEach(() => {
  page.search = 'workflow=flow-1'
  page.canAct = true
  answers = {
    '/api/workflow-definitions?archived=false': { workflows: [], examples: [], only_looking: null, kept_elsewhere: null },
    '/api/workflow-runs?state=open': { runs: [] },
    '/api/workflow-runs?state=open&workflow=flow-1': { runs: [] },
    '/api/workflow-runs?state=ended&workflow=flow-1': { runs: [] },
    '/api/workflow-drafts': { drafts: [] },
    '/api/workflow-drafts/draft-1': DRAFT,
    '/api/workflow-definitions/flow-1': {
      ...WORKFLOW,
      approval_warnings: [
        'Solo workspace warning: “Approve the change” requires an independent approver, but only 1 eligible member(s) can approve it.',
      ],
    },
  }
  page.request.mockReset().mockImplementation(async (path: string) => {
    if (path === '/api/workflow-drafts') return DRAFT
    if (!(path in answers)) throw new Error(`No answer for ${path}`)
    return answers[path]
  })
  page.push.mockReset()
})
afterEach(cleanup)

describe('Track A approval independence UI', () => {
  it('toggles inverted boolean checkbox and sends boolean requester_may_approve to /api/workflow-drafts', async () => {
    const onMade = vi.fn()
    show(
      <EditValues
        title="Approve staging"
        from={{ workflow: 'flow-1', based_on: 1 }}
        edits={[
          {
            path: ['steps', 0, 'approval', 0, 'requester_may_approve'],
            label: 'Require independent approver (different person from requester)',
            kind: 'boolean',
            value: false,
            invert: true,
          },
        ]}
        onMade={onMade}
        onClose={vi.fn()}
      />,
    )

    const checkbox = screen.getByRole('checkbox', {
      name: /Require independent approver/i,
    }) as HTMLInputElement
    // value: false (requester_may_approve=false) with invert=true -> checkbox checked
    expect(checkbox.checked).toBe(true)
    expect(checkbox.disabled).toBe(false)

    // Unchecking sets requester_may_approve: true (HITL confirmation)
    fireEvent.click(checkbox)
    expect(checkbox.checked).toBe(false)

    fireEvent.click(screen.getByRole('button', { name: 'See what changes' }))
    await waitFor(() => expect(onMade).toHaveBeenCalled())

    const postCall = page.request.mock.calls.find(([url, opts]) => url === '/api/workflow-drafts' && opts?.method === 'POST')
    expect(postCall).toBeTruthy()
    expect(JSON.parse(postCall![1].body).edits).toEqual([
      { path: ['steps', 0, 'approval', 0, 'requester_may_approve'], value: true },
    ])
  })

  it('renders locked checked checkbox with org lock reason when Layer 1 locks the step', () => {
    show(
      <EditValues
        title="Approve production deploy"
        from={{ workflow: 'flow-1', based_on: 1 }}
        edits={[
          {
            path: ['steps', 2, 'approval', 0, 'requester_may_approve'],
            label: 'Require independent approver (different person from requester)',
            kind: 'boolean',
            value: false,
            invert: true,
            locked: true,
            lock_reason: 'Locked by organisation policy (ENTERPRISE_LOCK_INDEPENDENT_APPROVAL=production_and_sensitive) because this step is classified as production.',
          },
        ]}
        onMade={vi.fn()}
        onClose={vi.fn()}
      />,
    )

    const checkbox = screen.getByRole('checkbox', {
      name: /Require independent approver/i,
    }) as HTMLInputElement
    expect(checkbox.checked).toBe(true)
    expect(checkbox.disabled).toBe(true)
    expect(screen.getByText(/ENTERPRISE_LOCK_INDEPENDENT_APPROVAL=production_and_sensitive/)).toBeTruthy()
  })

  it('displays solo-workspace deadlock warning on WorkflowView and StartDialog', async () => {
    show(<WorkflowsTab />)
    const banner = await screen.findByRole('region', { name: 'Approval independence warnings' })
    expect(banner.textContent).toContain('Solo workspace warning')

    fireEvent.click(screen.getByRole('button', { name: 'Start' }))
    const dialogAlert = await screen.findByRole('alert')
    expect(dialogAlert.textContent).toContain('Solo workspace warning')
  })
})

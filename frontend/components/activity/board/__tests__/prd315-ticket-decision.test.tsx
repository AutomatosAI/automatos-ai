/**
 * PRD-315 7.2 and 7.3: where a ticket is decided, and what a blocked one offers. The viewer is the one both styles open.
 *
 * Approve and Reject were the last thing in the part that scrolls, under the result, the task and the session. They are
 * at the viewer's foot now, outside that part, with the box a reason is typed in. The result comes first, and the task
 * and the session are folded. A ticket blocked for an approval has one Approve; the two other ways to start it are in
 * a menu and still do what they did.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import type { ReactNode } from 'react'

type Wrapped = { children?: ReactNode }

const calls = vi.hoisted(() => ({ status: vi.fn(), run: vi.fn(), grant: vi.fn(), approve: vi.fn(), reject: vi.fn() }))
const toasts = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))
const host = vi.hoisted(() => ({ role: 'editor' }))

vi.mock('@/components/workspace-provider', () => ({
  useWorkspaceOptional: () => ({ workspace: { role: host.role }, isLoading: false, canEdit: host.role !== 'viewer' }),
}))
vi.mock('@/components/ui/dialog', () => ({
  Dialog: ({ open, children }: Wrapped & { open: boolean }) => (open ? <>{children}</> : null),
  DialogContent: ({ children }: Wrapped) => <div>{children}</div>,
  DialogTitle: ({ children }: Wrapped) => <h2>{children}</h2>,
  DialogDescription: ({ children }: Wrapped) => <div>{children}</div>,
}))
vi.mock('../ticket-questions', () => ({ TicketQuestions: () => null }))
vi.mock('../ticket-approvals', () => ({ TicketApprovals: () => null }))
vi.mock('@/components/changes/ticket-changes', () => ({ TicketChanges: () => null }))
vi.mock('../ticket-pull-request', () => ({ TicketPullRequestSection: () => null }))
vi.mock('../ticket-actions-bar', () => ({ TicketActionsBar: () => null, CancelledBanner: () => null }))
vi.mock('../task-deliverables-panel', () => ({ TaskDeliverablesPanel: () => <div data-testid="deliverables" /> }))
vi.mock('../session-plan', () => ({ SessionPlanPanel: () => null }))
vi.mock('../use-live-task', () => ({ useLiveTask: (task: unknown) => task }))
vi.mock('@/components/shared', () => ({ PremiumIcon: () => null }))
vi.mock('@/hooks/use-approval-grants', () => ({ useGrantApproval: () => ({ mutate: calls.grant, isLoading: false }) }))
vi.mock('@/hooks/use-board-tasks', () => ({
  useUpdateTaskStatus: () => ({ mutate: calls.status, isLoading: false }),
  useRunTask: () => ({ mutate: calls.run, isLoading: false }),
  useApproveTask: () => ({ mutate: calls.approve, isLoading: false }),
  useRejectTask: () => ({ mutate: calls.reject, isLoading: false }),
  boardQueryKeys: { all: ['board'] },
}))
vi.mock('@/hooks/use-missions-api', () => ({
  useApproveMission: () => ({ mutate: vi.fn(), isLoading: false }),
  useRejectMission: () => ({ mutate: vi.fn(), isLoading: false }),
}))
vi.mock('@tanstack/react-query', () => ({ useQueryClient: () => ({ invalidateQueries: vi.fn() }) }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn() }) }))
vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: unknown; children: ReactNode }) => <a href={String(href)} {...rest}>{children}</a>,
}))
vi.mock('sonner', () => ({ toast: toasts }))

import { BoardTaskViewer } from '../board-task-viewer'
import type { BoardTask } from '@/types/board'

const RESULT = 'The autumn price list.'
const ASKED = 'Write the autumn price list for the cafe.'
const HELD = 'Awaiting human approval (grant #42): Ask before any Mission or task runs'

function ticket(over: Partial<BoardTask> = {}): BoardTask {
  return {
    id: '12', type: 'task', name: 'Price list', number: '#0012', status: 'review', priority: 'medium', tags: [],
    review_mode: 'human', source_id: '12', assignee: { agent_id: 7, agent_name: 'Words' },
    description: ASKED, result: RESULT, ...over,
  }
}

const open = (task: BoardTask, onOpenChange = vi.fn()) => {
  render(<BoardTaskViewer task={task} open onOpenChange={onOpenChange} />)
  return onOpenChange
}
const body = () => screen.getByTestId('ticket-body')
const foot = () => screen.getByTestId('ticket-foot')
/** Whether `first` comes before `second` in the viewer. */
const before = (first: Element, second: Element) =>
  Boolean(first.compareDocumentPosition(second) & Node.DOCUMENT_POSITION_FOLLOWING)

beforeEach(() => {
  localStorage.clear()
  host.role = 'editor'
  for (const spy of [...Object.values(calls), ...Object.values(toasts)]) spy.mockReset()
})
afterEach(cleanup)

describe('a ticket in review (PRD-315 7.2)', () => {
  it('has Approve and Reject at its foot, outside the part that scrolls', () => {
    open(ticket())
    expect(body()).not.toContainElement(foot())
    expect(within(foot()).getByRole('button', { name: 'Approve' })).toBeInTheDocument()
    expect(within(foot()).getByRole('button', { name: 'Reject' })).toBeInTheDocument()
    expect(within(body()).queryByRole('button', { name: /^(Approve|Reject)$/ })).not.toBeInTheDocument()
  })

  it('takes the reason in the foot too, above its button, and sends it', () => {
    open(ticket())
    fireEvent.click(within(foot()).getByRole('button', { name: 'Reject' }))
    const reason = within(foot()).getByRole('textbox', { name: /What's wrong\?/ })
    const send = within(foot()).getByRole('button', { name: 'Reject' })
    expect(before(reason, send)).toBe(true)
    fireEvent.change(reason, { target: { value: 'Name the cafe.' } })
    fireEvent.click(send)
    expect(calls.reject).toHaveBeenCalledWith({ taskId: '12', feedback: 'Name the cafe.' }, expect.anything())
  })

  it("has a mission's plan decided there as well", () => {
    open(ticket({ type: 'mission', mission_id: 'run-9', review_reason: 'mission_plan' }))
    expect(within(foot()).getByTestId('mission-verdict')).toBeInTheDocument()
    expect(within(foot()).getByRole('button', { name: 'Approve' })).toBeInTheDocument()
    expect(within(foot()).getByRole('button', { name: 'Reject' })).toBeInTheDocument()
  })

  it('has no foot for a viewer, who decides nothing', () => {
    host.role = 'viewer'
    open(ticket())
    expect(screen.queryByTestId('ticket-foot')).not.toBeInTheDocument()
    expect(within(body()).getByText(RESULT)).toBeInTheDocument()
  })

  it('has no foot on a ticket that is not in review', () => {
    open(ticket({ status: 'done' }))
    expect(screen.queryByTestId('ticket-foot')).not.toBeInTheDocument()
  })

  it('shows the result first, then folds what it was asked to do, saying how it begins', () => {
    open(ticket())
    const task = screen.getByTestId('original-task')
    const toggle = within(task).getByRole('button', { name: 'What it was asked to do' })
    expect(before(screen.getByText(RESULT), screen.getByTestId('deliverables'))).toBe(true)
    expect(before(screen.getByTestId('deliverables'), task)).toBe(true)
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    expect(within(task).getByTestId('card-summary')).toHaveTextContent(ASKED)
    fireEvent.click(toggle)
    expect(within(task).getByText(ASKED)).toBeVisible()
  })

  it('folds the session, and says without opening it why it sent the ticket here', () => {
    open(ticket({ runtime_ref: { runtime: 'cli', provider: 'claude', denials: 2, exit_reason: 'completed' } }))
    const session = screen.getByTestId('session-details')
    expect(within(session).getByTestId('card-summary')).toHaveTextContent('refused 2 tool calls')
    expect(within(session).getByText('Provider · model')).not.toBeVisible()
    fireEvent.click(within(session).getByRole('button', { name: 'claude session' }))
    expect(within(session).getByText('Provider · model')).toBeVisible()
  })

  it('keeps the notes of a ticket no session ran in the open', () => {
    open(ticket({ runtime_ref: { session_notes: [{ note: 'Waited for the menu' }] } }))
    expect(screen.queryByTestId('session-details')).not.toBeInTheDocument()
    expect(screen.getByText('Waited for the menu')).toBeVisible()
  })
})

describe('a ticket blocked for an approval (PRD-315 7.3)', () => {
  const blocked = (over: Partial<BoardTask> = {}) => ticket({ status: 'blocked', blocked_reason: HELD, result: undefined, ...over })
  const otherWays = () => fireEvent.keyDown(screen.getByRole('button', { name: 'Other ways' }), { key: 'Enter' })

  it('offers one Approve, which answers the approval it waits for', () => {
    open(blocked())
    const names = within(body()).getAllByRole('button').map((button) => button.textContent?.trim())
    expect(names).toEqual(['Approve', 'Other ways'])
    fireEvent.click(screen.getByRole('button', { name: 'Approve' }))
    expect(calls.grant).toHaveBeenCalledWith(42, expect.anything())
    const { onSuccess } = calls.grant.mock.calls[0][1] as { onSuccess: () => void }
    onSuccess()
    expect(toasts.success).toHaveBeenCalledWith(expect.stringMatching(/^Approved\./))
  })

  it('says a decision already made in the words of the buttons, never the store\'s', () => {
    open(blocked())
    fireEvent.click(screen.getByRole('button', { name: 'Approve' }))
    const { onError } = calls.grant.mock.calls[0][1] as { onError: (error: unknown) => void }
    onError(Object.assign(new Error('Grant is not pending (status: denied)'), { status: 422 }))
    expect(toasts.error).toHaveBeenLastCalledWith('This was already rejected. Nothing changed.')
    onError(new Error('HTTP 500: Internal Server Error'))
    expect(toasts.error).toHaveBeenLastCalledWith('Could not approve the ticket')
  })

  it('Move to In Progress, in the menu, still moves the card', async () => {
    open(blocked())
    otherWays()
    fireEvent.click(await screen.findByRole('menuitem', { name: /^Move to In Progress/ }))
    expect(calls.status).toHaveBeenCalledWith({ taskId: '12', status: 'in_progress' })
    expect(calls.grant).not.toHaveBeenCalled()
  })

  it('Run Now, in the menu, still runs it, and says whose hands it goes to', async () => {
    open(blocked())
    otherWays()
    const run = await screen.findByRole('menuitem', { name: /^Run Now/ })
    expect(run).toHaveTextContent('Gives it to Words straight away')
    fireEvent.click(run)
    expect(calls.run).toHaveBeenCalledWith({ taskId: '12' })
  })

  it('Run Now still needs an agent', async () => {
    open(blocked({ assignee: undefined }))
    otherWays()
    const run = await screen.findByRole('menuitem', { name: /^Run Now/ })
    expect(run).toHaveAttribute('aria-disabled', 'true')
    expect(run).toHaveTextContent('Assign an agent first.')
  })
})

describe('a ticket blocked for anything else', () => {
  it('has nothing to approve: Move to In Progress and Run Now stay in the open', () => {
    open(ticket({ status: 'blocked', blocked_code: 'stopped_by_you', blocked_reason: 'Stopped on the board', result: undefined }))
    expect(screen.queryByRole('button', { name: 'Approve' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Other ways' })).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Move to In Progress' }))
    expect(calls.status).toHaveBeenCalledWith({ taskId: '12', status: 'in_progress' })
    fireEvent.click(screen.getByRole('button', { name: 'Run Now' }))
    expect(calls.run).toHaveBeenCalledWith({ taskId: '12' })
  })
})

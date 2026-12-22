/**
 * PRD-314: the page Slack returns to. Allow sends the code and state once and opens the channel; Cancel sends
 * nothing and goes back to Channels; a refusal says the server's sentence with a way on; a closed "confirm it's
 * you" prompt can send the same code again.
 */
import { StrictMode } from 'react'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const nav = vi.hoisted(() => ({ search: '', router: { push: vi.fn(), replace: vi.fn() } }))
const api = vi.hoisted(() => ({ post: vi.fn() }))
const workspace = vi.hoisted(() => ({ loading: false }))

vi.mock('next/navigation', () => ({
  useSearchParams: () => new URLSearchParams(nav.search),
  useRouter: () => nav.router,
}))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => ({ workspaceId: 'ws-a', loading: workspace.loading, error: null }) }))
vi.mock('@/lib/theme-host/api', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/lib/theme-host/api')>()),
  useStepUp: <T,>(action: T): T => action,
}))

import SlackCallbackPage from '@/app/tools/slack/callback/page'
import {
  ADD_TO_SLACK, BACK_TO_CHANNELS, CONNECTING_TITLE, INCOMPLETE_ANSWER, SLACK_CALLBACK_PATH, TRY_AGAIN,
} from '@/components/settings/sections/channels/slack-connect'
import { StepUpFailedError } from '@/lib/theme-host/api'

const ALLOWED = 'code=code-1&state=state-1'

beforeEach(() => {
  nav.search = ''
  nav.router.push.mockReset()
  nav.router.replace.mockReset()
  api.post.mockReset()
  workspace.loading = false
})
afterEach(cleanup)

describe('the page Slack returns to (PRD-314)', () => {
  it('sends the code and state once and opens the connected channel', async () => {
    nav.search = ALLOWED
    api.post.mockResolvedValue({ id: 'ch-9', team: 'Example Bakery', reconnected: false })
    render(<StrictMode><SlackCallbackPage /></StrictMode>)

    expect(screen.getByText(CONNECTING_TITLE)).toBeInTheDocument()
    await waitFor(() => expect(nav.router.replace).toHaveBeenCalledWith('/settings/channels?open=ch-9'))
    expect(api.post).toHaveBeenCalledTimes(1)
    expect(api.post).toHaveBeenCalledWith(SLACK_CALLBACK_PATH, { code: 'code-1', state: 'state-1' })
  })

  it('goes back to Channels after Cancel, with nothing sent', async () => {
    nav.search = 'error=access_denied&state=state-1'
    render(<SlackCallbackPage />)

    await waitFor(() => expect(nav.router.replace).toHaveBeenCalledWith('/settings/channels?slack=cancelled'))
    expect(api.post).not.toHaveBeenCalled()
  })

  it("says the server's sentence on a refusal, and offers to start again", async () => {
    nav.search = ALLOWED
    const said = 'Slack did not accept this sign-in. Press Add to Slack to start again.'
    api.post.mockRejectedValue(Object.assign(new Error(said), { status: 400, body: { detail: said } }))
    render(<SlackCallbackPage />)

    expect(await screen.findByRole('alert')).toHaveTextContent(said)
    expect(screen.getByRole('button', { name: ADD_TO_SLACK })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: TRY_AGAIN })).not.toBeInTheDocument()
    expect(screen.getByRole('link', { name: BACK_TO_CHANNELS })).toHaveAttribute('href', '/settings/channels')
    expect(nav.router.replace).not.toHaveBeenCalled()
  })

  it.each(['', 'code=code-1', 'error=server_error'])('says Slack did not finish for "%s", with nothing sent', async (search) => {
    nav.search = search
    render(<SlackCallbackPage />)

    expect(await screen.findByRole('alert')).toHaveTextContent(INCOMPLETE_ANSWER)
    expect(api.post).not.toHaveBeenCalled()
  })

  it('sends the same code again when the person did not finish confirming it is them', async () => {
    nav.search = ALLOWED
    api.post.mockRejectedValueOnce(new StepUpFailedError({} as ConstructorParameters<typeof StepUpFailedError>[0]))
    api.post.mockResolvedValueOnce({ id: 'ch-9', team: 'Example Bakery', reconnected: true })
    render(<SlackCallbackPage />)

    fireEvent.click(await screen.findByRole('button', { name: TRY_AGAIN }))
    await waitFor(() => expect(nav.router.replace).toHaveBeenCalledWith('/settings/channels?open=ch-9'))
    expect(api.post.mock.calls[1]).toEqual(api.post.mock.calls[0])
  })

  it('waits for the workspace before it sends anything', () => {
    nav.search = ALLOWED
    workspace.loading = true
    render(<SlackCallbackPage />)
    expect(api.post).not.toHaveBeenCalled()
  })
})

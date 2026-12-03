/**
 * PRD-287 US-405 (§4.5 item 2, §4.7) — Settings → Models, section 2: "Agents that cannot run", rendered for
 * real over an apiClient double that answers `GET /api/models/agents/cannot-run` (`CannotRunOut`) and
 * `POST /api/models/agents/move` (`MoveOut`) in their wire shapes (`orchestrator/api/agent_model_moves.py`).
 *
 * - Absent when nobody is stopped; one plain line when the read fails.
 * - Each row: the name (Auto as "Auto"), the model and provider, the server's reason; a link to the provider's
 *   block for a missing or refused key.
 * - The fix posts that one agent with `to: "fix"`; no button without the fix, without `agents:update`, and
 *   for Auto without `workspace:manage`. A move the server refused shows its reason on the row.
 * - The agents running through a fallback, each with the server's sentence.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1', role: 'owner' }, isLoading: false }),
}))

import { AUTO_NAME, CANNOT_RUN_FAILED, CANNOT_RUN_TITLE, moveToFix } from '../agents/agent-move-copy'
import type { AgentCannotRun, CannotRunRead, MoveAnswer } from '../agents/agent-move-types'
import { CannotRunSection } from '../agents/cannot-run-section'
import type { CannotRunSectionProps } from '../agents/cannot-run-section'
import { canChangeAgents } from '../agents/agent-permission'

const WAIT = { timeout: 3000 }
const READ_PATH = '/api/models/agents/cannot-run'
const MOVE_PATH = '/api/models/agents/move'
const CLAUDE_FIX = { provider: 'anthropic', provider_label: 'Anthropic', model_id: 'claude-s', display_name: 'Claude S' }

function agent(agentId: number, name: string, code: string, message: string, extra: Partial<AgentCannotRun> = {}): AgentCannotRun {
  return {
    agent_id: agentId, name, provider: 'openai', provider_label: 'OpenAI', model_id: 'gpt-x', is_auto: false,
    reason: { code, message }, fix: CLAUDE_FIX, ...extra,
  }
}

const WRITER = agent(7, 'Writer', 'not_callable', 'No API key for OpenAI gpt-x: add one in Settings → Models.')
const EDITOR = agent(8, 'Editor', 'key_refused', 'OpenAI refused your key "Team key". Replace it in Settings.')
const ARCHIVIST = agent(9, 'Archivist', 'retired', 'gpt-old is no longer offered by OpenAI.', { model_id: 'gpt-old', fix: null })
const LIMITED = agent(10, 'Planner', 'outside_limit', 'This workspace is limited to chosen models.')
const AUTO = agent(1, 'Orchestrator', 'not_callable', 'No API key for OpenAI gpt-x.', { is_auto: true })

const FALLBACK = {
  agent_id: 12, name: 'Reader', provider: 'openai', provider_label: 'OpenAI', model_id: 'gpt-y', is_auto: false,
  served_by: 'openrouter', served_by_label: 'OpenRouter', message: 'running through OpenRouter (no OpenAI key)',
}

function read(agents: AgentCannotRun[], extra: Partial<CannotRunRead> = {}): CannotRunRead {
  return { agents, total: agents.length, more: 0, listed_max: 100, running_by_fallback: [], limited: false, ...extra }
}

let answer: CannotRunRead | null

function renderSection(props: Partial<CannotRunSectionProps> = {}) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return render(<CannotRunSection canMove canManage {...props} />, { wrapper })
}

function rowOf(agentId: number): Promise<HTMLElement> {
  return waitFor(() => {
    const found = screen.queryAllByTestId('cannot-run-agent').find((row) => row.getAttribute('data-agent') === String(agentId))
    if (!found) throw new Error(`no row for ${agentId}`)
    return found
  }, WAIT)
}

beforeEach(() => {
  answer = read([])
  Object.values(api).forEach((fn) => fn.mockReset())
  api.get.mockImplementation((path: string) => {
    if (path !== READ_PATH) return Promise.reject(new Error(`unexpected ${path}`))
    return answer ? Promise.resolve(answer) : Promise.reject(new Error('The read failed.'))
  })
})

afterEach(cleanup)

describe('when it is drawn', () => {
  it('is absent when the read lists nobody', async () => {
    const { container } = renderSection()
    await waitFor(() => expect(api.get).toHaveBeenCalledWith(READ_PATH), WAIT)
    expect(screen.queryByTestId('cannot-run')).toBeNull()
    expect(container).toBeEmptyDOMElement()
  })

  it('says in one plain line that the read failed, never an empty section', async () => {
    answer = null
    renderSection()
    expect(await screen.findByTestId('cannot-run-failed', {}, WAIT)).toHaveTextContent(CANNOT_RUN_FAILED)
    expect(screen.queryByTestId('cannot-run')).toBeNull()
  })
})

describe('each row', () => {
  it('names the agent, its model and the server’s reason, for every reason', async () => {
    answer = read([WRITER, EDITOR, ARCHIVIST, LIMITED, AUTO], { total: 7, more: 2 })
    renderSection()
    const section = await screen.findByTestId('cannot-run', {}, WAIT)
    expect(within(section).getByText(CANNOT_RUN_TITLE)).toBeInTheDocument()
    for (const stopped of [WRITER, EDITOR, ARCHIVIST, LIMITED]) {
      const row = await rowOf(stopped.agent_id)
      expect(row).toHaveTextContent(stopped.name)
      expect(row).toHaveTextContent(`${stopped.model_id} on OpenAI`)
      expect(within(row).getByTestId('cannot-run-reason')).toHaveTextContent(stopped.reason.message)
    }
    expect(await rowOf(AUTO.agent_id)).toHaveTextContent(AUTO_NAME)
    expect(await rowOf(AUTO.agent_id)).not.toHaveTextContent('Orchestrator')
    expect(screen.getByTestId('cannot-run-more')).toHaveTextContent('2 more')
  })

  it('links a missing or refused key to the provider’s block, and nothing else', async () => {
    answer = read([WRITER, EDITOR, ARCHIVIST, LIMITED])
    renderSection()
    const link = within(await rowOf(WRITER.agent_id)).getByRole('link', { name: 'Go to OpenAI under Providers' })
    expect(link).toHaveAttribute('href', '#model-provider-openai')
    expect(within(await rowOf(EDITOR.agent_id)).getByTestId('cannot-run-provider-link')).toBeInTheDocument()
    expect(within(await rowOf(ARCHIVIST.agent_id)).queryByTestId('cannot-run-provider-link')).toBeNull()
    expect(within(await rowOf(LIMITED.agent_id)).queryByTestId('cannot-run-provider-link')).toBeNull()
  })
})

describe('the fix', () => {
  it('posts that one agent with to: fix, and shows a refusal on its row', async () => {
    answer = read([WRITER, EDITOR])
    const refused: MoveAnswer = { moved: [], not_moved: [{ agent_id: 7, name: 'Writer', reason: 'Claude S does not do tool calling.' }] }
    api.post.mockResolvedValue(refused)
    renderSection()
    const row = await rowOf(WRITER.agent_id)
    fireEvent.click(within(row).getByRole('button', { name: 'Move Writer to Claude S on Anthropic' }))
    await waitFor(() => expect(api.post).toHaveBeenCalledWith(MOVE_PATH, { agent_ids: [7], to: 'fix' }), WAIT)
    expect(api.post).toHaveBeenCalledTimes(1)
    expect(await within(await rowOf(WRITER.agent_id)).findByTestId('cannot-run-not-moved', {}, WAIT))
      .toHaveTextContent('Claude S does not do tool calling.')
  })

  it('offers no button when the read has no fix', async () => {
    answer = read([ARCHIVIST])
    renderSection()
    const row = await rowOf(ARCHIVIST.agent_id)
    expect(within(row).queryByRole('button')).toBeNull()
    expect(within(row).getByTestId('cannot-run-reason')).toHaveTextContent(ARCHIVIST.reason.message)
  })

  it('offers no button to someone who may not change agents, who still reads the rows', async () => {
    answer = read([WRITER, AUTO])
    renderSection({ canMove: false, canManage: false })
    expect(within(await rowOf(WRITER.agent_id)).queryByRole('button')).toBeNull()
    expect(within(await rowOf(AUTO.agent_id)).queryByRole('button')).toBeNull()
    expect(screen.getByTestId('cannot-run-editors-only')).toBeInTheDocument()
  })

  it('offers Auto’s fix only to someone who may manage the workspace', async () => {
    answer = read([WRITER, AUTO])
    renderSection({ canMove: true, canManage: false })
    expect(within(await rowOf(WRITER.agent_id)).getByRole('button', { name: /^move writer to/i })).toHaveTextContent(moveToFix('Claude S'))
    expect(within(await rowOf(AUTO.agent_id)).queryByRole('button')).toBeNull()
  })

  it('an editor may move agents; a viewer may not', () => {
    expect(canChangeAgents('editor')).toBe(true)
    expect(canChangeAgents('viewer')).toBe(false)
    expect(canChangeAgents(undefined)).toBe(false)
  })
})

describe('agents running through a fallback', () => {
  it('lists each with the server’s sentence, below the rows', async () => {
    answer = read([WRITER], { running_by_fallback: [FALLBACK] })
    renderSection()
    const list = await screen.findByTestId('running-by-fallback', {}, WAIT)
    expect(within(list).getByTestId('fallback-agent')).toHaveTextContent('Reader · gpt-y on OpenAI: running through OpenRouter (no OpenAI key)')
  })
})

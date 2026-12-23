/**
 * PRD-307 §4.3 — "Versions and tests" on the Persona tab: it is about this agent's persona, starts with a custom prompt
 * typed and not saved yet, waits while another choice is unsaved, says what a version does to a ready persona, and is
 * read-only for a viewer. After a version went live, the persona and the agent are read again.
 */
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const world = vi.hoisted(() => ({
  canEdit: true, refetch: vi.fn(), persona: {} as unknown, api: { get: vi.fn(), put: vi.fn() },
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))
vi.mock('@/lib/api-client', () => ({ apiClient: world.api }))
vi.mock('@/components/prompts/versions-and-tests', () => import('@/components/prompts/__tests__/trigger-double'))
vi.mock('../../../agent-page-context', () => ({
  useAgentPage: () => ({ agentId: 12, canEdit: world.canEdit, refetch: world.refetch }),
}))

import { WENT_LIVE, givenTo } from '@/components/prompts/__tests__/trigger-double'
import { PREDEFINED_NOTE } from '@/components/prompts/copy'
import { AgentDraftProvider } from '../../../agent-draft'
import PersonaTab from '../../persona-tab'
import { CUSTOM_LABEL, MODE_LABELS } from '../persona-copy'

const CUSTOM = { agent_id: 12, persona_id: null, use_custom_persona: true, custom_persona_prompt: 'Be brief.' }
const CLERK = { agent_id: 12, persona_id: 'p1', persona_name: 'Clerk', system_prompt: 'You are a clerk.', use_custom_persona: false }

async function show(persona: unknown) {
  world.persona = persona
  render(<AgentDraftProvider><PersonaTab /></AgentDraftProvider>)
  await act(async () => {})
}

const versions = () => screen.getByTestId('versions-12')

beforeEach(() => {
  window.localStorage.clear()
  world.canEdit = true
  world.api.get.mockImplementation((path: string) =>
    Promise.resolve(path === '/api/agents/12/persona' ? world.persona : { items: [] }))
})
afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe('Versions and tests on the Persona tab', () => {
  it('is about this agent’s persona, with nothing typed', async () => {
    await show(CUSTOM)
    expect(givenTo(versions())).toEqual({ kind: 'agent_persona', target: '12', unsavedWords: null, held: false })
  })

  it('starts with the custom prompt typed and not saved yet', async () => {
    await show(CUSTOM)
    fireEvent.change(screen.getByLabelText(CUSTOM_LABEL), { target: { value: 'Be very brief.' } })
    expect(givenTo(versions())).toMatchObject({ unsavedWords: 'Be very brief.', held: false })
  })

  it('waits while another choice is not saved yet', async () => {
    await show(CUSTOM)
    fireEvent.click(screen.getByRole('radio', { name: new RegExp(MODE_LABELS.none) }))
    expect(givenTo(versions())).toMatchObject({ unsavedWords: null, held: true })
  })

  it('says what a version does to a ready persona', async () => {
    await show(CLERK)
    expect(givenTo(versions())).toMatchObject({ note: PREDEFINED_NOTE, held: false })
  })

  it('reads the persona and the agent again after a version went live', async () => {
    await show(CLERK)
    world.persona = { ...CUSTOM, custom_persona_prompt: WENT_LIVE }
    await act(async () => { fireEvent.click(screen.getByText('went live')) })
    expect(world.refetch).toHaveBeenCalledTimes(1)
    expect(await screen.findByLabelText(CUSTOM_LABEL)).toHaveValue(WENT_LIVE)
  })

  it('is read-only for a viewer', async () => {
    world.canEdit = false
    await show(CLERK)
    expect(givenTo(versions())).toEqual({ kind: 'agent_persona', target: '12', readOnly: true })
  })
})

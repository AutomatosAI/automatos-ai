/**
 * PRD-291 US-103, US-105, US-108 — the Persona tab: its three modes send the Configure popup's payloads
 * through the page's one Save; the part is dirty only after a change and clean after Save and Discard; no
 * part while the agent's persona has not answered or failed; a blank custom prompt is refused; a failed save
 * names the part; Custom starts from the chosen persona's prompt; a viewer reads text and changes nothing.
 * PRD-315 6.4: the persona the agent has comes first and the others are in a card that starts closed.
 */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const world = vi.hoisted(() => ({
  canEdit: true,
  refetch: vi.fn(),
  routes: {} as Record<string, unknown>,
  api: { get: vi.fn(), put: vi.fn(), post: vi.fn(), delete: vi.fn() },
}))

vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))
vi.mock('@/lib/api-client', () => ({ apiClient: world.api }))
vi.mock('../../../agent-page-context', () => ({
  useAgentPage: () => ({ agentId: 12, canEdit: world.canEdit, refetch: world.refetch }),
}))
vi.mock('@/components/shared/page/draft/draft-registry', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/components/shared/page/draft/draft-registry')>()
  return { ...actual, useDraftPart: vi.fn(actual.useDraftPart) }
})

import { useDraft, useDraftPart } from '@/components/shared/page/draft/draft-registry'
import { AgentDraftProvider } from '../../../agent-draft'
import PersonaTab from '../../persona-tab'
import { CUSTOM_NEEDS_PROMPT, LOAD_FAILED } from '../persona-copy'

const PENDING = Symbol('pending')
const FAIL = Symbol('fail')

const PERSONAS = {
  items: [
    { id: 'p1', name: 'Meticulous Clerk', category: 'Finance', voice_description: 'Checks every figure twice.', suggested_temperature: 0.3 },
    { id: 'p2', name: 'Audit Partner', category: 'Research', voice_description: 'Looks for what is missing.' },
  ],
}
const NONE = { agent_id: 12, persona_id: null, use_custom_persona: false, custom_persona_prompt: null }
const CLERK = { agent_id: 12, persona_id: 'p1', persona_name: 'Meticulous Clerk', system_prompt: 'You are a careful clerk.', use_custom_persona: false }
const CUSTOM = { agent_id: 12, persona_id: null, use_custom_persona: true, custom_persona_prompt: 'Be brief.' }

function answer(agentPersona: unknown) {
  world.routes = { '/api/agents/12/persona': agentPersona, '/api/personas': PERSONAS, '/api/personas/p2': { system_prompt: 'Find the gaps.' } }
}

function Readout() {
  const draft = useDraft()
  return (
    <div>
      <span data-testid="dirty">{String(draft.dirty)}</span>
      <span data-testid="tabs">{draft.dirtyAreas.join(',')}</span>
      <span data-testid="failure">{draft.failure ?? ''}</span>
      <button type="button" onClick={() => { void draft.saveAll() }}>save all</button>
      <button type="button" onClick={draft.discardAll}>discard all</button>
    </div>
  )
}

async function renderTab() {
  render(<AgentDraftProvider><PersonaTab /><Readout /></AgentDraftProvider>)
  await act(async () => {})
}

async function saveAll() {
  await act(async () => { fireEvent.click(screen.getByText('save all')) })
}

const registered = () => vi.mocked(useDraftPart).mock.calls.length > 0

beforeEach(() => {
  window.localStorage.clear()
  world.canEdit = true
  answer(NONE)
  world.api.get.mockImplementation((path: string) => {
    const route = world.routes[path]
    if (route === PENDING) return new Promise(() => {})
    if (route === FAIL || route === undefined) return Promise.reject(new Error(`offline: ${path}`))
    return Promise.resolve(route)
  })
  world.api.put.mockResolvedValue({})
  vi.spyOn(console, 'error').mockImplementation(() => {})
})
afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  vi.restoreAllMocks()
})

describe('PersonaTab, editing', () => {
  it('saves a predefined persona through the page Save, then is clean', async () => {
    await renderTab()
    expect(screen.getByLabelText('No persona')).toBeChecked()
    fireEvent.click(screen.getByLabelText('Predefined'))
    expect(screen.getByTestId('dirty')).toHaveTextContent('false')
    fireEvent.click(screen.getByLabelText('Meticulous Clerk'))
    expect(screen.getByTestId('tabs')).toHaveTextContent('persona')
    expect(screen.getByText('Selected')).toBeInTheDocument()
    await saveAll()
    expect(world.api.put).toHaveBeenCalledWith('/api/agents/12/persona', { use_custom: false, persona_id: 'p1' })
    expect(screen.getByTestId('dirty')).toHaveTextContent('false')
    expect(world.refetch).toHaveBeenCalled()
  })

  it('starts Custom from the chosen persona prompt and saves it as custom', async () => {
    answer(CLERK)
    await renderTab()
    fireEvent.click(screen.getByLabelText('Custom'))
    expect(await screen.findByDisplayValue('You are a careful clerk.')).toBeInTheDocument()
    expect(screen.getByText('Starts from the Meticulous Clerk persona')).toBeInTheDocument()
    expect(screen.getByTestId('persona-char-count')).toHaveTextContent('24 characters')
    await saveAll()
    expect(world.api.put).toHaveBeenCalledWith('/api/agents/12/persona', { use_custom: true, custom_prompt: 'You are a careful clerk.' })
  })

  it('reads the prompt of a persona chosen here before starting Custom from it', async () => {
    await renderTab()
    fireEvent.click(screen.getByLabelText('Predefined'))
    fireEvent.click(screen.getByLabelText('Audit Partner'))
    fireEvent.click(screen.getByLabelText('Custom'))
    expect(await screen.findByDisplayValue('Find the gaps.')).toBeInTheDocument()
    expect(world.api.get).toHaveBeenCalledWith('/api/personas/p2')
  })

  it('clears a stored persona with No persona', async () => {
    answer(CUSTOM)
    await renderTab()
    expect(screen.getByDisplayValue('Be brief.')).toBeInTheDocument()
    fireEvent.click(screen.getByLabelText('No persona'))
    await saveAll()
    expect(world.api.put).toHaveBeenCalledWith('/api/agents/12/persona', { use_custom: false, persona_id: null, custom_prompt: null })
  })

  it('goes back to the saved choice on Discard', async () => {
    answer(CLERK)
    await renderTab()
    fireEvent.click(screen.getByLabelText('No persona'))
    expect(screen.getByTestId('dirty')).toHaveTextContent('true')
    fireEvent.click(screen.getByText('discard all'))
    expect(screen.getByLabelText('Predefined')).toBeChecked()
    expect(screen.getByTestId('dirty')).toHaveTextContent('false')
  })

  it('refuses a blank custom prompt and says so beside the field', async () => {
    answer(CUSTOM)
    await renderTab()
    fireEvent.change(screen.getByLabelText('Custom persona prompt'), { target: { value: '  ' } })
    expect(screen.getAllByText(CUSTOM_NEEDS_PROMPT).length).toBeGreaterThan(0)
    await saveAll()
    expect(world.api.put).not.toHaveBeenCalled()
    expect(screen.getByTestId('failure')).toHaveTextContent('Persona was not saved: A custom persona needs a prompt')
    expect(screen.getByTestId('dirty')).toHaveTextContent('true')
  })

  it('names the part and stays dirty when the save fails', async () => {
    world.api.put.mockRejectedValue(Object.assign(new Error('Traceback'), { status: 500 }))
    await renderTab()
    fireEvent.click(screen.getByLabelText('Predefined'))
    fireEvent.click(screen.getByLabelText('Audit Partner'))
    await saveAll()
    expect(screen.getByTestId('failure')).toHaveTextContent(/^Persona was not saved\.$/)
    expect(screen.getByTestId('dirty')).toHaveTextContent('true')
  })

  it('opens a persona to show its system prompt', async () => {
    await renderTab()
    fireEvent.click(screen.getByLabelText('Predefined'))
    const [, audit] = screen.getAllByRole('button', { name: 'Show system prompt' })
    fireEvent.click(audit)
    expect(await screen.findByText('Find the gaps.')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Hide system prompt' })).toHaveAttribute('aria-expanded', 'true')
  })

  it('filters the personas by category', async () => {
    await renderTab()
    fireEvent.click(screen.getByLabelText('Predefined'))
    fireEvent.click(screen.getByRole('button', { name: 'Research' }))
    expect(screen.getAllByTestId('persona-row')).toHaveLength(1)
    expect(screen.getByLabelText('Audit Partner')).toBeInTheDocument()
  })
})

describe('PersonaTab, what the agent has comes first (PRD-315 6.4)', () => {
  const others = () => screen.getByTestId('other-personas')
  const openOthers = () => fireEvent.click(within(others()).getByRole('button', { name: /^Other personas/ }))

  it('shows the persona the agent has, and the others in a closed card that says how many', async () => {
    answer(CLERK)
    await renderTab()
    expect(within(screen.getByTestId('persona-has')).getByLabelText('Meticulous Clerk')).toBeChecked()
    expect(within(others()).getByTestId('card-summary')).toHaveTextContent('1 more to choose from')
    expect(screen.getByLabelText('Audit Partner')).not.toBeVisible()
    expect(screen.queryByRole('group', { name: 'Filter by category' })).toBeNull()
    openOthers()
    expect(screen.getByLabelText('Audit Partner')).toBeVisible()
    expect(screen.getByRole('group', { name: 'Filter by category' })).toBeVisible()
  })

  it('says on the closed card which one was picked and that it waits for Save, then puts it first once saved', async () => {
    answer(CLERK)
    await renderTab()
    openOthers()
    fireEvent.click(screen.getByLabelText('Audit Partner'))
    openOthers()
    expect(within(others()).getByTestId('card-summary')).toHaveTextContent('Selected: Audit Partner')
    expect(within(others()).getByTestId('unsaved-chip')).toBeInTheDocument()
    expect(screen.getByLabelText('Meticulous Clerk')).not.toBeChecked()
    await saveAll()
    expect(world.api.put).toHaveBeenCalledWith('/api/agents/12/persona', { use_custom: false, persona_id: 'p2' })
    expect(within(screen.getByTestId('persona-has')).getByLabelText('Audit Partner')).toBeChecked()
    expect(within(others()).queryByTestId('unsaved-chip')).toBeNull()
  })

  it('remembers in this browser that the card was opened', async () => {
    answer(CLERK)
    await renderTab()
    openOthers()
    cleanup()
    await renderTab()
    expect(screen.getByLabelText('Audit Partner')).toBeVisible()
  })

  it('shows every persona, with no card, to an agent that has none', async () => {
    await renderTab()
    fireEvent.click(screen.getByLabelText('Predefined'))
    expect(screen.queryByTestId('other-personas')).toBeNull()
    expect(screen.getByLabelText('Meticulous Clerk')).toBeVisible()
    expect(screen.getByLabelText('Audit Partner')).toBeVisible()
  })

  it('shows the first 12 of a long list, then more; a category is searched past them', async () => {
    const items = Array.from({ length: 30 }, (_, index) => ({ id: `x${index}`, name: `Persona ${index}`, category: index === 29 ? 'Legal' : 'Finance' }))
    world.routes = { ...world.routes, '/api/personas': { items } }
    await renderTab()
    fireEvent.click(screen.getByLabelText('Predefined'))
    expect(screen.getAllByTestId('persona-row')).toHaveLength(12)
    expect(screen.getByText('12 of 30 shown')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Show more' }))
    expect(screen.getAllByTestId('persona-row')).toHaveLength(24)
    fireEvent.click(screen.getByRole('button', { name: 'Legal' }))
    expect(screen.getByLabelText('Persona 29')).toBeVisible()
    expect(screen.getAllByTestId('persona-row')).toHaveLength(1)
  })
})

const VIEWPORT_CLASS = /(^|\s)(sm|md|lg|xl|2xl):/

describe('PersonaTab, layout (PRD-291 §4.9a)', () => {
  it('draws the ways of choosing as a tile grid with no viewport breakpoint class', async () => {
    await renderTab()
    const grid = screen.getByTestId('persona-mode-grid')
    expect(grid.style.gridTemplateColumns).toContain('auto-fill')
    expect(grid.style.gridTemplateColumns).toContain('15rem') // small enough for the three to share a row
    expect(grid.className).not.toMatch(VIEWPORT_CLASS)
    expect(grid.querySelectorAll('input[type="radio"]')).toHaveLength(3)
  })

  it('draws the personas as a tile grid, and an open one takes a row of its own', async () => {
    await renderTab()
    fireEvent.click(screen.getByLabelText('Predefined'))
    const grid = screen.getByTestId('persona-grid')
    expect(grid.tagName).toBe('UL')
    expect(grid.style.gridTemplateColumns).toContain('auto-fill')
    expect(grid.className).not.toMatch(VIEWPORT_CLASS)
    expect(screen.getAllByTestId('persona-row')).toHaveLength(2)
    fireEvent.click(screen.getAllByRole('button', { name: 'Show system prompt' })[1])
    expect(screen.getAllByTestId('persona-row')[1].className).toContain('col-span-full')
  })

  it('holds the custom prompt to the editing width and its hint to the readable one, with no 720px cap', async () => {
    answer(CUSTOM)
    await renderTab()
    const field = screen.getByLabelText('Custom persona prompt').closest('div') as HTMLElement
    expect(field.className).toContain('max-w-[60rem]')
    expect(field.querySelector('#agent-custom-persona-hint')?.className).toContain('max-w-prose')
    expect(screen.getByTestId('agent-tab-persona').outerHTML).not.toContain('max-w-[720px]')
  })

  it('holds a viewer to the same widths', async () => {
    world.canEdit = false
    answer(CLERK)
    await renderTab()
    const section = screen.getByTestId('persona-read-prompt').closest('section') as HTMLElement
    expect(section.className).toContain('max-w-[60rem]')
    expect(screen.getByTestId('agent-tab-persona').outerHTML).not.toContain('max-w-[720px]')
  })
})

describe('PersonaTab, before the read answers', () => {
  it('registers no part while the read has not answered', async () => {
    answer(PENDING)
    await renderTab()
    expect(screen.queryByRole('radio')).toBeNull()
    expect(registered()).toBe(false)
  })

  it('says the read failed, registers no part and reads again on Retry', async () => {
    answer(FAIL)
    await renderTab()
    expect(screen.getByText(LOAD_FAILED)).toBeInTheDocument()
    expect(registered()).toBe(false)
    answer(NONE)
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Retry' })) })
    await waitFor(() => expect(screen.getByLabelText('No persona')).toBeChecked())
    expect(registered()).toBe(true)
  })
})

describe('PersonaTab, for a viewer', () => {
  it('reads the choice and its prompt as text and changes nothing', async () => {
    world.canEdit = false
    answer(CLERK)
    await renderTab()
    expect(screen.getByTestId('persona-read-choice')).toHaveTextContent('Predefined: Meticulous Clerk')
    expect(screen.getByTestId('persona-read-prompt')).toHaveTextContent('You are a careful clerk.')
    expect(screen.queryByRole('radio')).toBeNull()
    expect(screen.queryByRole('textbox')).toBeNull()
    expect(registered()).toBe(false)
  })
})

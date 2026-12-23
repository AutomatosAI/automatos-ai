/**
 * PRD-315 6.5 — on the Model tab the model and the thinking level stay open; every other choice is in a card that
 * starts closed and says its value in one line. Open all and Close all, remembered in this browser; a closed card
 * keeps what was changed in it and says "Unsaved"; the session tools start open when they hold a warning; a folder
 * the host refuses is said on the closed card.
 */
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { KEPT_CARDS_KEY, loadModelTab, renderModelTab, unloadModelTab, type Detail, type RenderOptions } from './model-tab-stand-in'

const API_AGENT = { runtime: 'api' }
const CLI_AGENT = { runtime: 'cli', provider: 'claude', working_directory: '/w/repo', worktree_per_ticket: true }
const DEFAULTS = { model_id: 'model-a', provider: 'provider-a', temperature: 0.7, max_tokens: 2000, top_p: 1, frequency_penalty: 0, presence_penalty: 0 }
const CHANGED = { ...DEFAULTS, temperature: 0.3, max_tokens: 4000, top_p: 0.9 }
const GROUPS = {
  enabled: ['graph'],
  is_default: false,
  available: [
    { id: 'data', label: 'Data', description: '', tools: ['query_database'] },
    { id: 'graph', label: 'Knowledge Graph', description: '', tools: ['query_graph'] },
  ],
}
const DATABASE_GAP = { kind: 'workspace', capability: 'database', group: 'data', message: 'Sessions cannot query the database.', fix: { enable_group: 'data' } }
const REFUSED = { path: '/w/repo', valid: true, errors: [], explorer_root: null, browsable: false, allowed: false, allowed_roots: ['/allowed'], projects_dir: null }
const ALLOWED = { ...REFUSED, allowed: true, browsable: true, explorer_root: 'projects/repo' }

interface Install {
  readonly saved?: Detail
  /** What the saved agent answers with once `?groups=` asks about another selection. */
  readonly preview?: Detail
  readonly folder?: Detail
}

function apiMock({ saved = {}, preview = {}, folder = ALLOWED }: Install) {
  return vi.fn(async (path: string) => {
    if (path === '/api/v1/cli-hosts/health') return { registry: [], providers_online: [] }
    if (path === '/api/v1/cli-hosts/settings') return { session_tools: [] }
    if (path.startsWith('/api/v1/cli-hosts/workspace-check')) return folder
    if (path === '/api/v1/memory/profiles') return { profiles: [], enabled: true }
    if (path.startsWith('/api/agents/7?groups=')) return { ...saved, ...preview }
    if (path === '/api/agents/7') return saved
    throw new Error(`unexpected path ${path}`)
  })
}

async function draw(options: RenderOptions, install: Install = {}) {
  const request = apiMock({ saved: { configuration: options.configuration }, ...install })
  const loaded = await loadModelTab(request)
  const page = renderModelTab(loaded, { cards: 'start', ...options })
  return { request, loaded, page }
}

const card = (id: string) => screen.getByTestId(`model-card-${id}`)
const header = (id: string) => within(card(id)).getAllByRole('button')[0]
const isOpen = (id: string) => header(id).getAttribute('aria-expanded') === 'true'
const line = (id: string) => within(card(id)).getByTestId('card-summary')
const API_CARDS = ['runtime', 'profiles', 'temperature', 'max_tokens', 'advanced']

beforeEach(() => {
  window.localStorage.clear()
})

afterEach(() => {
  cleanup()
  unloadModelTab()
  vi.restoreAllMocks()
})

describe('an API agent as first seen', () => {
  it('has the model and the thinking level open, and every other card closed', async () => {
    await draw({ configuration: API_AGENT, modelConfig: DEFAULTS, thinkingSupport: 'supported' })
    const main = screen.getByTestId('model-main-card')
    expect(within(main).getByTestId('model-field')).toBeVisible()
    expect(within(main).getByRole('radiogroup', { name: 'Thinking' })).toBeVisible()
    expect(API_CARDS.map(isOpen)).toEqual(API_CARDS.map(() => false))
    expect(screen.queryAllByRole('slider')).toHaveLength(0)
    expect(screen.queryByRole('radiogroup', { name: 'Runtime' })).not.toBeInTheDocument()
  })

  it('says each value in one line, and that it is the default', async () => {
    await draw({ configuration: API_AGENT, modelConfig: DEFAULTS })
    expect(line('runtime')).toHaveTextContent('API model')
    expect(line('profiles')).toHaveTextContent('Runtime profile: Full. Memory profile: Workspace default.')
    expect(line('temperature')).toHaveTextContent('Default: 0.70')
    expect(line('max_tokens')).toHaveTextContent('Default: 2,000 tokens')
    expect(line('advanced')).toHaveTextContent('Default: Top P 1.00, Frequency penalty 0.00, Presence penalty 0.00')
  })

  it('says a value that is not the default without calling it one', async () => {
    await draw({ configuration: { ...API_AGENT, runtime_profile: 'lean', memory_profile: 'one-customer' }, modelConfig: CHANGED })
    expect(line('temperature').textContent).toBe('0.30')
    expect(line('max_tokens').textContent).toBe('4,000 tokens')
    expect(line('advanced').textContent).toBe('Top P 0.90, Frequency penalty 0.00, Presence penalty 0.00')
    expect(line('profiles')).toHaveTextContent('Runtime profile: Lean. Memory profile: one-customer.')
  })

  it('reads a system agent as Full, whatever is stored', async () => {
    await draw({ configuration: { ...API_AGENT, runtime_profile: 'lean' }, systemAgent: true })
    expect(line('profiles')).toHaveTextContent('Runtime profile: Full.')
  })
})

describe('opening and closing', () => {
  it('a card opens from its header, and its slider still reaches the form', async () => {
    const { page } = await draw({ configuration: API_AGENT, modelConfig: DEFAULTS })
    fireEvent.click(header('temperature'))
    const slider = screen.getByRole('slider', { name: 'Temperature' })
    expect(slider).toBeVisible()
    expect(screen.queryAllByRole('slider')).toHaveLength(1)
    fireEvent.change(slider, { target: { value: '1.2' } })
    expect(page.setModelConfig).toHaveBeenCalledWith('temperature', 1.2)
  })

  it('Advanced is a card of its own that opens on its three settings', async () => {
    await draw({ configuration: API_AGENT, modelConfig: DEFAULTS })
    fireEvent.click(header('advanced'))
    expect(screen.getAllByRole('slider').map((slider) => slider.getAttribute('aria-label'))).toEqual([
      'Top P (nucleus sampling)', 'Frequency penalty', 'Presence penalty',
    ])
  })

  it('Open all opens every card, Close all closes them, and this browser remembers', async () => {
    const { loaded } = await draw({ configuration: API_AGENT, modelConfig: DEFAULTS })
    fireEvent.click(screen.getByRole('button', { name: 'Open all' }))
    expect(API_CARDS.every(isOpen)).toBe(true)
    expect(screen.getAllByRole('slider')).toHaveLength(5)
    fireEvent.click(screen.getByRole('button', { name: 'Close all' }))
    expect(API_CARDS.some(isOpen)).toBe(false)
    fireEvent.click(header('runtime'))
    expect(JSON.parse(window.localStorage.getItem(KEPT_CARDS_KEY) ?? '{}')).toMatchObject({ runtime: true, advanced: false })
    cleanup()
    renderModelTab(loaded, { configuration: API_AGENT, modelConfig: DEFAULTS, cards: 'kept' })
    expect(isOpen('runtime')).toBe(true)
    expect(isOpen('advanced')).toBe(false)
  })

  it('has no Open all when the profiles are the only card', async () => {
    await draw({ configuration: CLI_AGENT, sessionMode: { on: false, failed: false } })
    expect(card('profiles')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Open all' })).not.toBeInTheDocument()
  })
})

describe('an edit not yet saved', () => {
  it('stays when its card is closed, and only that card says so', async () => {
    await draw({ configuration: API_AGENT, modelConfig: DEFAULTS })
    fireEvent.click(header('max_tokens'))
    fireEvent.change(screen.getByRole('slider', { name: 'Max output tokens' }), { target: { value: '8000' } })
    fireEvent.click(header('max_tokens'))
    expect(isOpen('max_tokens')).toBe(false)
    expect(line('max_tokens').textContent).toBe('8,000 tokens')
    expect(within(card('max_tokens')).getByTestId('unsaved-chip')).toBeInTheDocument()
    expect(screen.getAllByTestId('unsaved-chip')).toHaveLength(1)
  })

  it.each([
    ['the model', () => fireEvent.click(screen.getByRole('button', { name: 'pick a model' }))],
    ['the thinking level', () => fireEvent.click(screen.getByRole('radio', { name: 'High' }))],
  ])('%s marks the card that stays open', async (_name, edit) => {
    await draw({ configuration: API_AGENT, modelConfig: DEFAULTS, thinkingSupport: 'supported' })
    expect(screen.queryByTestId('unsaved-chip')).not.toBeInTheDocument()
    edit()
    expect(within(screen.getByTestId('model-main-card')).getByTestId('unsaved-chip')).toBeInTheDocument()
    expect(screen.getAllByTestId('unsaved-chip')).toHaveLength(1)
  })

  it('a runtime profile picked marks the profiles, and their line says the pick', async () => {
    await draw({ configuration: API_AGENT, modelConfig: DEFAULTS })
    fireEvent.click(header('profiles'))
    await waitFor(() => expect(screen.getByRole('radio', { name: 'Lean' })).toBeEnabled())
    fireEvent.click(screen.getByRole('radio', { name: 'Lean' }))
    fireEvent.click(header('profiles'))
    expect(line('profiles')).toHaveTextContent('Runtime profile: Lean.')
    expect(within(card('profiles')).getByTestId('unsaved-chip')).toBeInTheDocument()
  })
})

describe('a session agent', () => {
  it('has its CLI and model open, and says the folder and the tools on their closed cards', async () => {
    await draw({ configuration: CLI_AGENT, sessionToolGaps: [] }, { saved: { session_tool_groups: GROUPS, session_tool_gaps: [] } })
    expect(screen.getByLabelText('CLI')).toBeVisible()
    expect(line('runtime')).toHaveTextContent('Session on your machine')
    expect(line('folder')).toHaveTextContent('/w/repo, a git worktree for each ticket')
    await waitFor(() => expect(line('session-tools').textContent).toBe('1 on of 2: Knowledge Graph'))
    expect(['runtime', 'folder', 'profiles', 'session-tools'].some(isOpen)).toBe(false)
  })

  it('says a folder the host refuses on the closed card, and asks the host once', async () => {
    const saved = { session_tool_groups: GROUPS, session_tool_gaps: [] }
    const { request } = await draw({ configuration: CLI_AGENT, sessionToolGaps: [] }, { saved, folder: REFUSED })
    expect(await screen.findByTestId('folder-warning', {}, { timeout: 2000 })).toHaveTextContent('Your CLI host may only run sessions inside: /allowed')
    expect(isOpen('folder')).toBe(false)
    expect(request.mock.calls.filter(([path]) => String(path).includes('workspace-check'))).toHaveLength(1)
  })

  it('says nothing of a folder the host allows', async () => {
    await draw({ configuration: CLI_AGENT, sessionToolGaps: [] }, { saved: { session_tool_groups: GROUPS, session_tool_gaps: [] } })
    await waitFor(() => expect(screen.getByTestId('workspace-check')).toHaveTextContent('Browsable in the Canvas'), { timeout: 2000 })
    expect(screen.queryByTestId('folder-warning')).not.toBeInTheDocument()
  })

  it('starts the tools open on a warning, and answering it does not close them', async () => {
    const saved = { session_tool_groups: GROUPS, session_tool_gaps: [DATABASE_GAP] }
    await draw({ configuration: CLI_AGENT, sessionToolGaps: [DATABASE_GAP] }, { saved, preview: { session_tool_gaps: [] } })
    expect(isOpen('session-tools')).toBe(true)
    fireEvent.click(await screen.findByRole('button', { name: 'Turn on Data' }))
    await waitFor(() => expect(screen.queryByTestId('session-capability-gaps')).not.toBeInTheDocument(), { timeout: 2000 })
    expect(isOpen('session-tools')).toBe(true)
    fireEvent.click(header('session-tools'))
    expect(line('session-tools').textContent).toBe('2 on of 2: Data, Knowledge Graph')
    expect(within(card('session-tools')).getByTestId('unsaved-chip')).toBeInTheDocument()
  })

  it('starts the tools open when they could not be read', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    const request = apiMock({ saved: {} })
    const loaded = await loadModelTab(vi.fn(async (path: string) => {
      if (path === '/api/agents/7') throw new Error('500')
      return request(path)
    }))
    renderModelTab(loaded, { configuration: CLI_AGENT, cards: 'start' })
    await waitFor(() => expect(isOpen('session-tools')).toBe(true))
    expect(screen.getByTestId('session-tools-failed')).toBeVisible()
  })

  it('counts the notes a closed card holds', async () => {
    const renamed = { kind: 'skill', skill: 'note-taking', tools: [], instead: { platform_board_summary: 'board_summary' } }
    await draw({ configuration: CLI_AGENT, sessionToolGaps: [renamed] }, { saved: { session_tool_groups: GROUPS, session_tool_gaps: [renamed] } })
    await waitFor(() => expect(line('session-tools').textContent).toBe('1 on of 2: Knowledge Graph. 1 note to read'))
  })
})

describe('a viewer', () => {
  it('opens the same cards and reads the values as text', async () => {
    await draw({ configuration: API_AGENT, modelConfig: CHANGED, canEdit: false })
    expect(line('max_tokens').textContent).toBe('4,000 tokens')
    fireEvent.click(screen.getByRole('button', { name: 'Open all' }))
    expect(screen.getByTestId('model-setting-max_tokens')).toBeVisible()
    expect(screen.queryAllByRole('slider')).toHaveLength(0)
    expect(screen.queryAllByRole('radio')).toHaveLength(0)
  })
})

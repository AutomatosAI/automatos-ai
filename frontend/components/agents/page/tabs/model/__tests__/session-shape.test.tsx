/**
 * PRD-290 §4.4, US-114 — a session agent's Model tab while session mode is on: the session line, CLI and
 * Model (optional), the workspace folder group and the session tools, each edit to the page's settings
 * form. Moved from the Runtime section's tests (`components/agents/__tests__/runtime-section.test.tsx`,
 * "RuntimeSection", "RuntimeSection session tool gaps" and the drawn half of "RuntimeSection gap tone"),
 * now in the page's context in place of the popup's.
 */
import { cleanup, fireEvent, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { SESSION_AGENT_MODEL_LINE } from '@/components/agents/agent-model-field'
import { loadModelTab, renderModelTab, unloadModelTab, type Detail } from './model-tab-stand-in'

const HEALTH = {
  registry: [
    { id: 'claude', label: 'Claude Code', model_hint: 'aliases', model_placeholder: 'fable · opus' },
    { id: 'codex', label: 'Codex', model_hint: 'a ChatGPT-plan model', model_placeholder: 'gpt-5.5' },
  ],
  providers_online: ['claude'],
}

const CLI_AGENT = { runtime: 'cli', provider: 'claude' }
const CHECK = {
  path: '/w/repo', valid: true, errors: [], explorer_root: 'projects/repo', browsable: true,
  allowed: true, allowed_roots: ['/w'], projects_dir: '/w',
}

/** apiClient.request by path: the session reads, the saved agent and the memory profiles. */
function apiMock(saved: Detail = { configuration: CLI_AGENT }) {
  return vi.fn(async (path: string) => {
    if (path === '/api/v1/cli-hosts/health') return HEALTH
    if (path === '/api/v1/cli-hosts/settings') return { session_tools: [] }
    if (path.startsWith('/api/v1/cli-hosts/workspace-check')) return CHECK
    if (path === '/api/v1/memory/profiles') return { profiles: [], enabled: true }
    if (path.startsWith('/api/agents/7')) return saved
    throw new Error(`unexpected path ${path}`)
  })
}

afterEach(() => {
  cleanup()
  unloadModelTab()
  vi.restoreAllMocks()
})

describe('the session shape', () => {
  it('draws the line, CLI, Model (optional), the folder group and no API setting', async () => {
    const loaded = await loadModelTab(apiMock())
    renderModelTab(loaded, { configuration: CLI_AGENT, modelConfig: { temperature: 0.3 } })
    expect(screen.getByTestId('agent-model-session')).toHaveTextContent(SESSION_AGENT_MODEL_LINE)
    expect(screen.getByLabelText('CLI')).toBeInTheDocument()
    expect(screen.getByLabelText(/Model \(optional\)/)).toBeInTheDocument()
    expect(screen.getByLabelText(/Workspace folder/)).toBeInTheDocument()
    expect(screen.getByTestId('cli-worktree')).toHaveTextContent('Run each ticket in its own git worktree')
    // D18: none of the five settings, no closed field, and the old sentence is gone
    expect(screen.queryByTestId('model-settings')).not.toBeInTheDocument()
    expect(screen.queryByRole('slider')).not.toBeInTheDocument()
    expect(screen.queryByTestId('model-field')).not.toBeInTheDocument()
    expect(screen.queryByText(/do not apply to sessions/)).not.toBeInTheDocument()
  })

  it('reports edits field by field to the settings form', async () => {
    const loaded = await loadModelTab(apiMock())
    const page = renderModelTab(loaded, { configuration: CLI_AGENT })
    fireEvent.change(screen.getByLabelText(/Model \(optional\)/), { target: { value: 'fable' } })
    fireEvent.change(screen.getByLabelText(/Workspace folder/), { target: { value: '/w/repo' } })
    fireEvent.click(screen.getByRole('checkbox', { name: /own git worktree/ }))
    expect(page.setRuntimeField).toHaveBeenCalledWith('cli_model', 'fable')
    expect(page.setRuntimeField).toHaveBeenCalledWith('cli_working_directory', '/w/repo')
    expect(page.setRuntimeField).toHaveBeenCalledWith('cli_worktree', false)
    expect(page.setModelConfig).not.toHaveBeenCalled()
  })

  it("says what the host makes of the folder, with the Canvas link", async () => {
    const loaded = await loadModelTab(apiMock())
    renderModelTab(loaded, { configuration: { ...CLI_AGENT, working_directory: '/w/repo' } })
    await waitFor(() => expect(screen.getByTestId('workspace-check')).toHaveTextContent('Browsable in the Canvas as projects/repo'), { timeout: 2000 })
    expect(screen.getByTestId('workspace-open-canvas')).toHaveAttribute('href', '/chat?repo=projects%2Frepo')
  })
})

// PRD-245 S1.5: the gap lines come from the saved agent (the page's read of it), not the form.
describe('session tool gaps', () => {
  it('reads one line per skill that calls tools a session works differently on', async () => {
    const loaded = await loadModelTab(apiMock())
    renderModelTab(loaded, {
      configuration: CLI_AGENT,
      sessionToolGaps: [
        { skill: 'web-research', tools: ['composio_execute'], instead: { platform_submit_report: 'submit_report' } },
        { skill: 'note-taking', tools: [], instead: { platform_board_summary: 'board_summary' } },
      ],
    })
    const gaps = screen.getByTestId('session-tool-gaps')
    expect(gaps.textContent).toContain('web-research calls `platform_submit_report` — in a session that work is `submit_report`.')
    expect(gaps.textContent).toContain('It also calls `composio_execute`, which a session cannot use.')
    expect(gaps.textContent).toContain('note-taking calls `platform_board_summary`')
  })

  it('says nothing for no gaps (null or []) or an older backend', async () => {
    const loaded = await loadModelTab(apiMock())
    renderModelTab(loaded, { configuration: CLI_AGENT, sessionToolGaps: null })
    expect(screen.queryByTestId('session-tool-gaps')).not.toBeInTheDocument()
    // the settings answer carries an empty `session_tools`, so the flat tool line does not render either
    expect(screen.queryByTestId('session-tools')).not.toBeInTheDocument()
    cleanup()
    renderModelTab(loaded, { configuration: CLI_AGENT, sessionToolGaps: [] })
    expect(screen.queryByTestId('session-tool-gaps')).not.toBeInTheDocument()
  })

  // PRD-256 F430: a skill that calls a tool the agent's sessions cannot use is said in the warning tone.
  it('renders a skill gap with missing tools in the warning tone and a renamed one muted', async () => {
    const loaded = await loadModelTab(apiMock())
    renderModelTab(loaded, {
      configuration: CLI_AGENT,
      sessionToolGaps: [
        { skill: 'social-video-director', tools: ['platform_list_deliverables'] },
        { skill: 'note-taking', tools: [], instead: { platform_board_summary: 'board_summary' } },
      ],
    })
    const [missing, renamed] = Array.from(screen.getByTestId('session-tool-gaps').querySelectorAll('p'))
    expect(missing.textContent).toContain('which a session cannot use')
    expect(missing).toHaveAttribute('data-tone', 'warning')
    expect(missing.className).toBe(loaded.runtime.GAP_WARNING_CLASS)
    expect(renamed).toHaveAttribute('data-tone', 'note')
    expect(renamed.className).toBe(loaded.runtime.GAP_NOTE_CLASS)
  })
})

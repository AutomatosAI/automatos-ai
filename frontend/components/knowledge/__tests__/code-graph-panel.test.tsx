/**
 * PRD-315 3.7 — CodeGraph with no project is one card with the button that adds the first, in place of figures at zero
 * and empty tabs. It waits for the server before it says there are none, and a failed read is not "none".
 *
 * PRD-315 4.13 — the page's head opens the dialog, so the panel is told whether it is open and has no button of its own
 * once there is a project.
 */
import { useState, type ReactNode } from 'react'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  codegraphListProjects: vi.fn(), codegraphIndexGithub: vi.fn(), codegraphDeleteProject: vi.fn(),
}))
const current = vi.hoisted(() => ({ workspaceId: null as string | null, loading: false }))
vi.mock('@/hooks/use-workspace', () => ({ useWorkspace: () => ({ ...current, error: null }) }))
const toastError = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { error: toastError, success: vi.fn() } }))
vi.mock('../CodeGraphVisualization', () => ({ CodeGraphVisualization: () => null }))
vi.mock('@/components/theme-host/placement-slot', () => ({
  EMPTY_STATE_MASCOT_SLOT: 'empty-state.mascot@1', usePlacementBase: () => ({}), PlacementSlot: ({ fallback }: { fallback: ReactNode }) => fallback,
}))

import { CodeGraphPanel } from '../CodeGraphPanel'

/** The panel under a head with the button that opens its dialog, as the page draws it. */
function Panel() {
  const [open, setOpen] = useState(false)
  return (
    <>
      <button type="button" onClick={() => setOpen(true)}>Index repo</button>
      <CodeGraphPanel indexOpen={open} onIndexOpenChange={setOpen} />
    </>
  )
}

const PROJECT = {
  id: 1, name: 'sample-project', source_type: 'github', source_url: 'https://github.com/example/sample', branch: 'main', language: 'python',
  total_files: 12, total_symbols: 3400, total_relationships: 900, last_indexed: '2026-01-02T00:00:00Z', index_duration_seconds: 3, status: 'active',
}
/** The line of figures above the tabs (PRD-315 6.10). */
const figures = () => screen.queryByRole('list', { name: 'Code graph figures' })
const indexButtons = () => screen.queryAllByRole('button', { name: 'Index GitHub Repo' })
const fill = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } })
const submit = () => act(async () => { fireEvent.click(screen.getByRole('button', { name: 'Index Repository' })) })

async function openDialogFromEmptyCard() {
  render(<Panel />)
  await screen.findByText('No projects yet')
  fireEvent.click(indexButtons()[0])
  await screen.findByRole('dialog')
}

beforeEach(() => {
  Object.assign(current, { workspaceId: 'ws-1', loading: false })
  api.codegraphListProjects.mockReset().mockResolvedValue([])
  api.codegraphIndexGithub.mockReset().mockResolvedValue({})
  api.codegraphDeleteProject.mockReset().mockResolvedValue({})
  toastError.mockReset()
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('CodeGraph with projects', () => {
  it('has no button of its own to index another: the head opens the same dialog', async () => {
    api.codegraphListProjects.mockResolvedValue([PROJECT])
    render(<Panel />)
    expect(await screen.findByText('sample-project')).toBeInTheDocument()
    expect(indexButtons()).toHaveLength(0)
    fireEvent.click(screen.getByRole('button', { name: 'Index repo' }))
    expect(await screen.findByRole('dialog', { name: 'Index GitHub Repository' })).toBeInTheDocument()
  })
})

describe('deleting a project (PRD-315 8.5)', () => {
  const question = () => screen.findByRole('alertdialog')
  const answer = async (name: string) => fireEvent.click(within(await question()).getByRole('button', { name }))

  async function askToDelete() {
    api.codegraphListProjects.mockResolvedValue([PROJECT])
    render(<Panel />)
    fireEvent.click(await screen.findByRole('button', { name: 'Delete this project' }))
  }

  it('asks by name, and deletes it once the question is answered', async () => {
    await askToDelete()
    expect(await question()).toHaveTextContent('Delete the project sample-project?')
    expect(await question()).toHaveTextContent('This cannot be undone.')
    expect(api.codegraphDeleteProject).not.toHaveBeenCalled()

    api.codegraphListProjects.mockResolvedValue([])
    await answer('Delete')
    await waitFor(() => expect(api.codegraphDeleteProject).toHaveBeenCalledWith(1))
    expect(await screen.findByText('No projects yet')).toBeInTheDocument()
    expect(screen.queryByRole('alertdialog')).toBeNull()
  })

  it('says it was not deleted, and keeps the question open', async () => {
    vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    api.codegraphDeleteProject.mockRejectedValue(new Error('Internal server error'))
    await askToDelete()
    await answer('Delete')
    await waitFor(() => expect(toastError).toHaveBeenCalledWith('sample-project was not deleted', { description: 'Internal server error' }))
    expect(await question()).toBeInTheDocument()
  })
})

describe('CodeGraph with no projects', () => {
  it('is one card with the button that adds one: no figures at zero, no empty tabs', async () => {
    render(<Panel />)
    expect(await screen.findByText('No projects yet')).toBeInTheDocument()
    expect(indexButtons()).toHaveLength(1)
    expect(figures()).toBeNull()
    expect(screen.queryByRole('tab')).toBeNull()
  })

  it('does not say there are none before the server has answered', async () => {
    let answer: (projects: unknown[]) => void = () => undefined
    api.codegraphListProjects.mockReturnValue(new Promise((resolve) => { answer = resolve }))
    render(<Panel />)
    expect(screen.getByText('Loading projects...')).toBeInTheDocument()
    expect(screen.queryByText('No projects yet')).toBeNull()
    await act(async () => { answer([PROJECT]) })
    expect(screen.getByText('sample-project')).toBeInTheDocument()
  })

  it('a failed read says so, and can be tried again', async () => {
    api.codegraphListProjects.mockRejectedValueOnce(new Error('The server did not answer'))
    render(<Panel />)
    expect(await screen.findByText('Unable to load your projects')).toBeInTheDocument()
    expect(screen.getByText('The server did not answer')).toBeInTheDocument()
    expect(screen.queryByText('No projects yet')).toBeNull()
    expect(indexButtons()).toHaveLength(1)
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(await screen.findByText('No projects yet')).toBeInTheDocument()
  })

  it('the button indexes the first repository, and its figures and tabs then show', async () => {
    await openDialogFromEmptyCard()
    fill('Project Name', 'sample-project')
    fill('GitHub Repository URL', 'https://github.com/example/sample.git')
    api.codegraphListProjects.mockResolvedValue([PROJECT])
    await submit()
    expect(api.codegraphIndexGithub).toHaveBeenCalledWith({
      project_name: 'sample-project', github_url: 'https://github.com/example/sample.git', branch: 'main', auth_token: undefined,
      exclude_patterns: ['node_modules', '__pycache__', '.git', 'dist', 'build', '.next'],
    })
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    await waitFor(() => expect(figures()).toHaveTextContent('1 project12 files indexed3,400 functions and classes900 connections between them'))
    expect(screen.getAllByRole('tab')).toHaveLength(3)
    expect(screen.getByText('sample-project')).toBeInTheDocument()
  })

  it('the dialog says what is missing and what the server refused, and keeps what was typed', async () => {
    await openDialogFromEmptyCard()
    await submit()
    expect(screen.getByRole('alert')).toHaveTextContent('Project name and GitHub URL are required')
    expect(api.codegraphIndexGithub).not.toHaveBeenCalled()
    fill('Project Name', 'sample-project')
    fill('GitHub Repository URL', 'https://github.com/example/private.git')
    api.codegraphIndexGithub.mockRejectedValue(new Error('Repository not found'))
    await submit()
    expect(screen.getByRole('alert')).toHaveTextContent('Repository not found')
    expect(screen.getByLabelText('Project Name')).toHaveValue('sample-project')
    expect(toastError).not.toHaveBeenCalled()
  })

  it('says so in a toast when the dialog was closed before the server refused', async () => {
    let refuse: (reason: Error) => void = () => undefined
    await openDialogFromEmptyCard()
    fill('Project Name', 'sample-project')
    fill('GitHub Repository URL', 'https://github.com/example/private.git')
    api.codegraphIndexGithub.mockReturnValue(new Promise((_resolve, reject) => { refuse = reject }))
    await submit()
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    await act(async () => { refuse(new Error('Repository not found')) })
    expect(toastError).toHaveBeenCalledWith('Could not index the repository', { description: 'Repository not found' })
  })
})

describe('the workspace on screen', () => {
  const OTHER = { ...PROJECT, id: 2, name: 'other-project' }

  /** A read whose answer the test gives. */
  function answeredLater() {
    let answer: (projects: unknown[]) => void = () => undefined
    api.codegraphListProjects.mockReturnValueOnce(new Promise((resolve) => { answer = resolve }))
    return (projects: unknown[]) => act(async () => { answer(projects) })
  }

  function switchTo(workspaceId: string, rerender: (ui: JSX.Element) => void) {
    current.workspaceId = workspaceId
    rerender(<Panel />)
  }

  it('is waited for: the projects are read once, when it is known', async () => {
    Object.assign(current, { workspaceId: null, loading: true })
    api.codegraphListProjects.mockResolvedValue([PROJECT])
    const { rerender } = render(<Panel />)
    expect(screen.getByText('Loading projects...')).toBeInTheDocument()
    expect(api.codegraphListProjects).not.toHaveBeenCalled()

    current.loading = false
    switchTo('ws-1', rerender)
    expect(await screen.findByText('sample-project')).toBeInTheDocument()
    expect(api.codegraphListProjects).toHaveBeenCalledTimes(1)
  })

  it('when switched, the last one\'s projects go at once, and the new one\'s are read', async () => {
    api.codegraphListProjects.mockResolvedValueOnce([PROJECT])
    const { rerender } = render(<Panel />)
    await screen.findByText('sample-project')

    const answer = answeredLater()
    switchTo('ws-2', rerender)
    expect(screen.queryByText('sample-project')).toBeNull()
    expect(screen.getByText('Loading projects...')).toBeInTheDocument()
    await answer([OTHER])
    expect(screen.getByText('other-project')).toBeInTheDocument()
  })

  it('when switched, a late answer for the last one changes nothing', async () => {
    const answerFirst = answeredLater()
    const { rerender } = render(<Panel />)
    const answerSecond = answeredLater()
    switchTo('ws-2', rerender)
    await answerFirst([PROJECT])
    expect(screen.queryByText('sample-project')).toBeNull()
    expect(screen.getByText('Loading projects...')).toBeInTheDocument()

    await answerSecond([OTHER])
    expect(screen.getByText('other-project')).toBeInTheDocument()
  })

  it('when switched, a late answer of the indexing poll changes nothing', async () => {
    vi.useFakeTimers()
    try {
      api.codegraphListProjects.mockResolvedValueOnce([{ ...PROJECT, status: 'indexing' }])
      const { rerender } = render(<Panel />)
      await act(async () => { await vi.advanceTimersByTimeAsync(0) })
      const answerPoll = answeredLater()
      await act(async () => { await vi.advanceTimersByTimeAsync(5000) })
      expect(api.codegraphListProjects).toHaveBeenCalledTimes(2)

      api.codegraphListProjects.mockResolvedValueOnce([OTHER])
      switchTo('ws-2', rerender)
      await act(async () => { await vi.advanceTimersByTimeAsync(0) })
      await answerPoll([PROJECT])
      expect(screen.getByText('other-project')).toBeInTheDocument()
      expect(screen.queryByText('sample-project')).toBeNull()
    } finally {
      vi.useRealTimers()
    }
  })
})

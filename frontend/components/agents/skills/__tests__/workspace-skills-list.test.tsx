/**
 * PRD-315 6.1 — the workspace's skills are rows with one menu each, twenty at a time, with a switch to cards that this
 * browser remembers. The search and the filters look through every skill, drawn or not.
 */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

interface EditorProps { open: boolean; mode: string; skillId: number | null; onClose: (didChange: boolean) => void; onAssigned: () => void }

const skill = vi.hoisted(() => (id: number, more: Record<string, unknown> = {}) => ({
  skill_id: id, name: `Skill ${id}`, description: `What skill ${id} does`, category: null, skill_version: null, tags: [],
  estimated_tokens: 10, skill_source: null, enabled_at: null, origin: 'marketplace', forked_from_skill_id: null,
  assigned_agent_count: 0, ...more,
}))
const api = vi.hoisted(() => ({ listWorkspaceSkills: vi.fn(), deleteWorkspaceSkill: vi.fn(), disableWorkspaceSkill: vi.fn() }))
const workspace = vi.hoisted(() => ({ workspace: { id: 'w1' } }))
const editor = vi.hoisted(() => ({ props: null as EditorProps | null }))

vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => workspace }))
vi.mock('@/hooks/use-skills-api', () => ({ useSkillsApi: () => api }))
vi.mock('@/hooks/use-system-config-api', () => ({ useSystemIcons: () => ({ data: undefined }) }))
vi.mock('@/hooks/use-mobile', () => ({ useIsMobile: () => false }))
vi.mock('@/components/shared', () => ({ PremiumIcon: () => <span /> }))
vi.mock('../skill-editor-modal', () => ({
  SkillEditorModal: (props: EditorProps) => {
    editor.props = props
    return null
  },
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

import { WorkspaceSkillsTab } from '../workspace-skills-tab'

const rows = () => screen.queryAllByTestId('skill-row')
const cards = () => screen.queryAllByTestId('skill-card')

function workspaceHas(skills: ReturnType<typeof skill>[]) {
  api.listWorkspaceSkills.mockResolvedValue({ items: skills, marketplace_total: 300 })
}

async function openMenuOf(name: string) {
  fireEvent.keyDown(screen.getByRole('button', { name: `Actions for ${name}` }), { key: 'Enter' })
  return screen.findByRole('menu')
}

beforeEach(() => {
  localStorage.clear()
  editor.props = null
  for (const call of Object.values(api)) call.mockReset()
  api.deleteWorkspaceSkill.mockResolvedValue(true)
  api.disableWorkspaceSkill.mockResolvedValue(true)
})
afterEach(cleanup)

describe('the list', () => {
  it('opens as rows, twenty of them, and shows more until every skill is drawn', async () => {
    workspaceHas(Array.from({ length: 45 }, (_, index) => skill(index + 1)))
    render(<WorkspaceSkillsTab />)
    await waitFor(() => expect(rows()).toHaveLength(20))
    expect(cards()).toHaveLength(0)
    expect(screen.getByText('20 of 45 shown')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Show more' }))
    fireEvent.click(screen.getByRole('button', { name: 'Show more' }))
    expect(rows()).toHaveLength(45)
    expect(screen.queryByRole('button', { name: 'Show more' })).toBeNull()
  })

  it('the search finds a skill whose row is not drawn', async () => {
    workspaceHas(Array.from({ length: 45 }, (_, index) => skill(index + 1)))
    render(<WorkspaceSkillsTab />)
    await waitFor(() => expect(rows()).toHaveLength(20))
    expect(screen.queryByText('Skill 44')).toBeNull()
    fireEvent.change(screen.getByPlaceholderText('Search skills…'), { target: { value: 'skill 44' } })
    expect(rows()).toHaveLength(1)
    expect(screen.getByRole('button', { name: 'Skill 44' })).toBeInTheDocument()
  })

  it('a filter counts and draws skills whose rows are not drawn', async () => {
    workspaceHas(Array.from({ length: 45 }, (_, index) => skill(index + 1, index > 41 ? { origin: 'workspace' } : {})))
    render(<WorkspaceSkillsTab />)
    await waitFor(() => expect(rows()).toHaveLength(20))
    const created = screen.getByRole('button', { name: /^Created here/ })
    expect(created).toHaveTextContent('3')
    fireEvent.click(created)
    expect(rows()).toHaveLength(3)
  })

  it('switches to cards, and comes back as cards', async () => {
    workspaceHas([skill(1), skill(2)])
    const { unmount } = render(<WorkspaceSkillsTab />)
    await waitFor(() => expect(rows()).toHaveLength(2))
    fireEvent.click(screen.getByRole('button', { name: 'Grid view' }))
    expect(cards()).toHaveLength(2)
    expect(rows()).toHaveLength(0)
    unmount()
    render(<WorkspaceSkillsTab />)
    await waitFor(() => expect(cards()).toHaveLength(2))
  })

  it('a failed read says so and can be tried again, and does not say there are none', async () => {
    api.listWorkspaceSkills.mockRejectedValueOnce(new Error('network'))
    render(<WorkspaceSkillsTab />)
    expect(await screen.findByText('The skills did not load')).toBeInTheDocument()
    expect(screen.queryByText('No skills yet')).toBeNull()
    workspaceHas([skill(1)])
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    await waitFor(() => expect(rows()).toHaveLength(1))
  })
})

describe('a row', () => {
  it('says what the skill is, where it came from and how many agents use it', async () => {
    workspaceHas([skill(1, { assigned_agent_count: 2 }), skill(2, { origin: 'workspace', forked_from_skill_id: 9 })])
    render(<WorkspaceSkillsTab />)
    await waitFor(() => expect(rows()).toHaveLength(2))
    const [first, second] = rows()
    expect(within(first).getByText('What skill 1 does')).toBeInTheDocument()
    expect(within(first).getByText('Marketplace')).toBeInTheDocument()
    expect(within(first).getByText('2 agents')).toBeInTheDocument()
    expect(within(second).getByText('Forked')).toBeInTheDocument()
    expect(within(second).getByText('Unassigned')).toBeInTheDocument()
  })

  it('opens from its name', async () => {
    workspaceHas([skill(7)])
    render(<WorkspaceSkillsTab />)
    fireEvent.click(await screen.findByRole('button', { name: 'Skill 7' }))
    expect(editor.props).toMatchObject({ open: true, mode: 'view', skillId: 7 })
  })

  it('edits from its menu, and reads the skills again after a change', async () => {
    workspaceHas([skill(7)])
    render(<WorkspaceSkillsTab />)
    await waitFor(() => expect(rows()).toHaveLength(1))
    const menu = await openMenuOf('Skill 7')
    fireEvent.click(within(menu).getByRole('menuitem', { name: 'Fork & edit' }))
    expect(editor.props).toMatchObject({ open: true, mode: 'edit', skillId: 7 })
    act(() => editor.props?.onClose(true))
    await waitFor(() => expect(api.listWorkspaceSkills).toHaveBeenCalledTimes(2))
    expect(editor.props).toMatchObject({ open: false })
  })

  it('counts the agent the editor gave the skill to, with the editor still open', async () => {
    workspaceHas([skill(7)])
    render(<WorkspaceSkillsTab />)
    fireEvent.click(await screen.findByRole('button', { name: 'Skill 7' }))
    expect(screen.getByText('Unassigned')).toBeInTheDocument()
    workspaceHas([skill(7, { assigned_agent_count: 1 })])
    act(() => editor.props?.onAssigned())
    expect(await screen.findByText('1 agent')).toBeInTheDocument()
    expect(editor.props).toMatchObject({ open: true, skillId: 7 })
  })

  it('takes a marketplace skill out of the workspace from its menu, once the person says yes', async () => {
    workspaceHas([skill(7)])
    render(<WorkspaceSkillsTab />)
    await waitFor(() => expect(rows()).toHaveLength(1))
    const menu = await openMenuOf('Skill 7')
    fireEvent.click(within(menu).getByRole('menuitem', { name: 'Remove from workspace' }))
    const question = await screen.findByRole('alertdialog', { name: 'Remove the skill Skill 7 from this workspace?' })
    expect(api.disableWorkspaceSkill).not.toHaveBeenCalled()
    fireEvent.click(within(question).getByRole('button', { name: 'Remove' }))
    await waitFor(() => expect(api.disableWorkspaceSkill).toHaveBeenCalledWith('w1', 7))
    expect(api.deleteWorkspaceSkill).not.toHaveBeenCalled()
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
  })

  it('Cancel removes nothing, and a refused removal keeps the question open', async () => {
    workspaceHas([skill(7)])
    api.disableWorkspaceSkill.mockResolvedValue(false)
    render(<WorkspaceSkillsTab />)
    await waitFor(() => expect(rows()).toHaveLength(1))
    fireEvent.click(within(await openMenuOf('Skill 7')).getByRole('menuitem', { name: 'Remove from workspace' }))
    fireEvent.click(within(await screen.findByRole('alertdialog')).getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(api.disableWorkspaceSkill).not.toHaveBeenCalled()

    fireEvent.click(within(await openMenuOf('Skill 7')).getByRole('menuitem', { name: 'Remove from workspace' }))
    const question = await screen.findByRole('alertdialog')
    fireEvent.click(within(question).getByRole('button', { name: 'Remove' }))
    await waitFor(() => expect(api.disableWorkspaceSkill).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(within(question).getByRole('button', { name: 'Remove' })).toBeEnabled())
    expect(screen.getByRole('alertdialog')).toBeInTheDocument()
  })

  it("deletes the workspace's own skill, and offers no removal while an agent uses one", async () => {
    workspaceHas([skill(7, { origin: 'workspace' }), skill(8, { origin: 'workspace', assigned_agent_count: 1 })])
    render(<WorkspaceSkillsTab />)
    await waitFor(() => expect(rows()).toHaveLength(2))
    const used = await openMenuOf('Skill 8')
    expect(within(used).getAllByRole('menuitem').map((item) => item.textContent)).toEqual(['View', 'Edit'])
    fireEvent.keyDown(used, { key: 'Escape' })
    await waitFor(() => expect(screen.queryByRole('menu')).toBeNull())

    const own = await openMenuOf('Skill 7')
    fireEvent.click(within(own).getByRole('menuitem', { name: 'Delete from workspace' }))
    const question = await screen.findByRole('alertdialog', { name: 'Delete the skill Skill 7 from this workspace?' })
    fireEvent.click(within(question).getByRole('button', { name: 'Delete' }))
    await waitFor(() => expect(api.deleteWorkspaceSkill).toHaveBeenCalledWith('w1', 7))
  })
})

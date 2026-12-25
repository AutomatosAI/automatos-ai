/**
 * The skill editor saves what the person cleared, lets a description changed in SKILL.md be taken from there, and
 * says when it gave the skill to an agent.
 */
import type { ReactNode } from 'react'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  getWorkspaceSkillContent: vi.fn(), createWorkspaceSkill: vi.fn(), updateWorkspaceSkill: vi.fn(), deleteWorkspaceSkill: vi.fn(),
  assignSkillsToAgent: vi.fn(),
}))
const workspace = vi.hoisted(() => ({ workspace: { id: 'w1' } }))

vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => workspace }))
vi.mock('@/hooks/use-agent-api', () => ({ useAgents: () => ({ data: [{ id: 4, name: 'Writer' }] }) }))
vi.mock('@/hooks/use-skills-api', () => ({ useSkillsApi: () => api, SkillScanError: class extends Error {} }))
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn() }) }))
// Radix's select needs layout jsdom lacks: a plain select stands in.
vi.mock('@/components/ui/select', () => ({
  Select: ({ value, onValueChange, children }: { value: string; onValueChange: (value: string) => void; children: ReactNode }) => (
    <select aria-label="Assign skill to agent" value={value} onChange={(event) => onValueChange(event.target.value)}>
      <option value="">No agent</option>
      {children}
    </select>
  ),
  SelectTrigger: () => null,
  SelectValue: () => null,
  SelectContent: ({ children }: { children: ReactNode }) => <>{children}</>,
  SelectItem: ({ value, children }: { value: string; children: ReactNode }) => <option value={value}>{children}</option>,
}))

import { SkillEditorModal } from '../skill-editor-modal'

const CONTENT = '---\nname: weekly-report\ndescription: Writes the week\n---\n\n# Weekly report\n'
const SKILL = {
  skill_id: 7, name: 'weekly-report', description: 'Writes the week', category: 'reporting', tags: ['week'], skill_version: null,
  skill_source: null, content: CONTENT, origin: 'workspace', forked_from_skill_id: null, editable: true,
}

async function openEditor() {
  const onAssigned = vi.fn()
  const onClose = vi.fn()
  render(<SkillEditorModal open mode="edit" skillId={7} onClose={onClose} onAssigned={onAssigned} />)
  await screen.findByDisplayValue('reporting')
  return { onAssigned, onClose }
}

const change = (shown: string, value: string) => fireEvent.change(screen.getByDisplayValue(shown), { target: { value } })

beforeEach(() => {
  for (const call of Object.values(api)) call.mockReset()
  api.getWorkspaceSkillContent.mockResolvedValue(SKILL)
  api.updateWorkspaceSkill.mockResolvedValue({ success: true, skill_id: 7, warnings: [] })
})
afterEach(cleanup)

describe('saving an edited skill', () => {
  it('sends the cleared tags as none, and closes as changed', async () => {
    const { onClose } = await openEditor()
    change('week', '')
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(onClose).toHaveBeenCalledWith(true))
    expect(api.updateWorkspaceSkill).toHaveBeenCalledWith('w1', 7, {
      content: CONTENT, description: 'Writes the week', category: 'reporting', tags: [], acknowledge_warnings: false,
    })
  })

  it('does not send the old description over one changed in SKILL.md', async () => {
    await openEditor()
    const edited = CONTENT.replace('Writes the week', 'Sums up the week')
    fireEvent.change(screen.getByPlaceholderText(/# Skill body/), { target: { value: edited } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(api.updateWorkspaceSkill).toHaveBeenCalledTimes(1))
    const sent = api.updateWorkspaceSkill.mock.calls[0][2]
    expect(sent.content).toBe(edited)
    expect(sent.description).toBeUndefined()
  })
})

describe('giving a skill to an agent', () => {
  async function assign() {
    const calls = await openEditor()
    fireEvent.change(screen.getByLabelText('Assign skill to agent'), { target: { value: '4' } })
    fireEvent.click(screen.getByRole('button', { name: 'Assign' }))
    await waitFor(() => expect(api.assignSkillsToAgent).toHaveBeenCalledWith(4, [7], false))
    return calls
  }

  it('says so once it is done, and stays open', async () => {
    api.assignSkillsToAgent.mockResolvedValue(true)
    const { onAssigned, onClose } = await assign()
    await waitFor(() => expect(onAssigned).toHaveBeenCalledTimes(1))
    expect(onClose).not.toHaveBeenCalled()
  })

  it('says nothing when it was refused', async () => {
    api.assignSkillsToAgent.mockResolvedValue(false)
    const { onAssigned } = await assign()
    await waitFor(() => expect(screen.getByRole('button', { name: 'Assign' })).toBeEnabled())
    expect(onAssigned).not.toHaveBeenCalled()
  })
})

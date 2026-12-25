/**
 * PRD-315 8.5 — Delete in the skill editor asks in the shared dialog, by the skill's name. It closes the editor once the
 * skill is gone, and stays open when the server refuses.
 */
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  getWorkspaceSkillContent: vi.fn(), createWorkspaceSkill: vi.fn(), updateWorkspaceSkill: vi.fn(), deleteWorkspaceSkill: vi.fn(),
  assignSkillsToAgent: vi.fn(),
}))
const workspace = vi.hoisted(() => ({ workspace: { id: 'w1' } }))

vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => workspace }))
vi.mock('@/hooks/use-agent-api', () => ({ useAgents: () => ({ data: [] }) }))
vi.mock('@/hooks/use-skills-api', () => ({ useSkillsApi: () => api, SkillScanError: class extends Error {} }))
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn() }) }))

import { SkillEditorModal } from '../skill-editor-modal'

const SKILL = {
  skill_id: 7, name: 'weekly-report', description: null, category: null, tags: [], skill_version: null, skill_source: null,
  content: '# Weekly report', origin: 'workspace', forked_from_skill_id: 3, editable: true,
}

async function askToDelete() {
  const onClose = vi.fn()
  render(<SkillEditorModal open mode="view" skillId={7} onClose={onClose} onAssigned={vi.fn()} />)
  fireEvent.click(await screen.findByRole('button', { name: 'Delete' }))
  const question = await screen.findByRole('alertdialog', { name: 'Delete the skill weekly-report?' })
  return { onClose, question }
}

beforeEach(() => {
  for (const call of Object.values(api)) call.mockReset()
  api.getWorkspaceSkillContent.mockResolvedValue(SKILL)
})
afterEach(cleanup)

describe('deleting a skill from its editor', () => {
  it('asks first, says what is lost, and Cancel deletes nothing', async () => {
    const { onClose, question } = await askToDelete()
    expect(question).toHaveTextContent('every agent that uses it loses it')
    expect(question).toHaveTextContent('The Marketplace skill it was copied from can still be added.')
    fireEvent.click(within(question).getByRole('button', { name: 'Cancel' }))

    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(api.deleteWorkspaceSkill).not.toHaveBeenCalled()
    expect(onClose).not.toHaveBeenCalled()
  })

  it('deletes it once confirmed, and closes the editor as changed', async () => {
    api.deleteWorkspaceSkill.mockResolvedValue(true)
    const { onClose, question } = await askToDelete()
    fireEvent.click(within(question).getByRole('button', { name: 'Delete' }))

    await waitFor(() => expect(onClose).toHaveBeenCalledWith(true))
    expect(api.deleteWorkspaceSkill).toHaveBeenCalledWith('w1', 7)
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
  })

  it('stays open when the server refuses', async () => {
    api.deleteWorkspaceSkill.mockResolvedValue(false)
    const { onClose, question } = await askToDelete()
    fireEvent.click(within(question).getByRole('button', { name: 'Delete' }))

    await waitFor(() => expect(api.deleteWorkspaceSkill).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(within(question).getByRole('button', { name: 'Delete' })).toBeEnabled())
    expect(screen.getByRole('alertdialog')).toBeInTheDocument()
    expect(onClose).not.toHaveBeenCalled()
  })
})

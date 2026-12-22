/** PRD-315 2.9 — the count on the chosen filter is in that button's text colour, so it reads on the button's fill. */
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const skill = vi.hoisted(() => (id: number, origin: string, agents: number) => ({
  skill_id: id, name: `Skill ${id}`, description: null, category: null, skill_version: null, tags: [],
  estimated_tokens: 10, skill_source: null, enabled_at: null, origin, forked_from_skill_id: null,
  assigned_agent_count: agents,
}))
const api = vi.hoisted(() => ({
  listWorkspaceSkills: async () => ({
    items: [skill(1, 'workspace', 1), skill(2, 'marketplace', 0), skill(3, 'marketplace', 0)], marketplace_total: 9,
  }),
  deleteWorkspaceSkill: vi.fn(),
  disableWorkspaceSkill: vi.fn(),
}))
const workspace = vi.hoisted(() => ({ workspace: { id: 'w1' } }))

vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => workspace }))
vi.mock('@/hooks/use-skills-api', () => ({ useSkillsApi: () => api }))
vi.mock('@/hooks/use-system-config-api', () => ({ useSystemIcons: () => ({ data: undefined }) }))
vi.mock('@/hooks/use-mobile', () => ({ useIsMobile: () => false }))
vi.mock('@/components/shared', () => ({ PremiumIcon: () => <span /> }))
vi.mock('../skill-editor-modal', () => ({ SkillEditorModal: () => null }))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

import { WorkspaceSkillsTab } from '../workspace-skills-tab'

beforeEach(() => localStorage.clear())
afterEach(cleanup)

describe('the skills filters', () => {
  it('writes the count of the chosen filter in the colour that reads on its fill', async () => {
    render(<WorkspaceSkillsTab />)
    await screen.findByText('Skill 1')
    const installed = screen.getByRole('button', { name: /^Installed/ })
    expect(within(installed).getByText('2')).toHaveClass('text-muted-foreground')

    fireEvent.click(installed)
    expect(within(installed).getByText('2')).toHaveClass('text-primary-foreground')
    expect(within(installed).getByText('2')).not.toHaveClass('text-muted-foreground')
    expect(within(screen.getByRole('button', { name: /^Created here/ })).getByText('1')).toHaveClass('text-muted-foreground')
  })
})

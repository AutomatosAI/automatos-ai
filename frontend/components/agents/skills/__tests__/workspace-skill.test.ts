/** A skill's category in words: one with none says so, whether it never had one or it was cleared. */
import { describe, expect, it } from 'vitest'

import { categoryLabel, type WorkspaceSkill } from '../workspace-skill'

const skill = (category: string | null): WorkspaceSkill => ({
  skill_id: 1, name: 'note-taking', description: null, category, skill_version: null, tags: null, estimated_tokens: 0,
  skill_source: null, enabled_at: null, origin: 'workspace', forked_from_skill_id: null, assigned_agent_count: 0,
})

describe('categoryLabel', () => {
  it.each([[null, 'Uncategorised'], ['', 'Uncategorised'], ['Writing', 'Writing']])('%j reads %s', (category, label) => {
    expect(categoryLabel(skill(category))).toBe(label)
  })
})

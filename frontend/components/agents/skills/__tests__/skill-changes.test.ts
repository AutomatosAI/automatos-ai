/** What saving an edited skill sends, for a field changed in the form, in the SKILL.md block, in both or in neither. */
import { describe, expect, it } from 'vitest'

import type { WorkspaceSkillContent } from '@/hooks/use-skills-api'
import { frontmatterBlock, skillChanges, type SkillForm } from '../skill-changes'

const FILE = `---
name: weekly-report
description: Writes the week
category: reporting
tags:
  - week
  - report
version: 1.0.0
---

# Weekly report
`

const LOADED: WorkspaceSkillContent = {
  skill_id: 7, name: 'weekly-report', description: 'Writes the week', category: 'reporting', tags: ['week', 'report'],
  skill_version: '1.0.0', skill_source: null, content: FILE, origin: 'workspace', forked_from_skill_id: null, editable: true,
}

const asLoaded: SkillForm = { content: FILE, description: 'Writes the week', category: 'reporting', tagsText: 'week, report' }
const saved = (changes: Partial<SkillForm>, loaded: Partial<WorkspaceSkillContent> = {}) =>
  skillChanges({ ...LOADED, ...loaded }, { ...asLoaded, ...changes })

describe('frontmatterBlock', () => {
  it('reads a value with the lines that follow it, up to the next key', () => {
    expect(frontmatterBlock(FILE, 'description')).toBe('description: Writes the week')
    expect(frontmatterBlock(FILE, 'tags')).toBe('tags:\n  - week\n  - report')
  })

  it('finds nothing for a key that is not there, or below the block', () => {
    expect(frontmatterBlock(FILE, 'license')).toBe('')
    expect(frontmatterBlock('# No block\ncategory: reporting\n', 'category')).toBe('')
  })
})

describe('skillChanges', () => {
  it('sends a field cleared in the form as empty', () => {
    expect(saved({ description: ' ', category: '', tagsText: '' })).toEqual({ content: FILE, description: '', category: '', tags: [] })
  })

  it('leaves out a field changed only in the file, so the file is taken', () => {
    const content = FILE
      .replace('Writes the week', 'Sums up the week')
      .replace('category: reporting', 'category: finance')
      .replace('  - report\n', '')
    expect(saved({ content })).toEqual({ content, description: undefined, category: undefined, tags: undefined })
  })

  it('sends the field when both were changed', () => {
    const content = FILE.replace('Writes the week', 'Sums up the week')
    expect(saved({ content, description: 'From the form' }).description).toBe('From the form')
  })

  it('sends what the skill has when neither was changed, though its file says something else', () => {
    const cleared = saved({ description: '', tagsText: '' }, { description: null, tags: [] })
    expect(cleared).toMatchObject({ description: '', tags: [] })
    expect(saved({ content: `${FILE}\nMore.` })).toMatchObject({ description: 'Writes the week', category: 'reporting', tags: ['week', 'report'] })
  })

  it("keeps the skill's tags when the file has them as anything but a list", () => {
    const content = FILE.replace('tags:\n  - week\n  - report', 'tags: week, year')
    expect(saved({ content }).tags).toEqual(['week', 'report'])
    const list = FILE.replace('tags:\n  - week\n  - report', 'tags: [week, year]')
    expect(saved({ content: list }).tags).toBeUndefined()
  })
})

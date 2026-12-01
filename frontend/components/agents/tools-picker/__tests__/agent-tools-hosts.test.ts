/**
 * PRD-286 Wave 3 (US-301) — the three agent forms draw the one Tools tab (AgentToolsPicker), and
 * none keeps its own copy: no tool list of its own, no old empty text, and each file is shorter
 * than it was with its copy. The picker's behaviour is tested in agent-tools-picker.test.tsx.
 */
import { existsSync, readFileSync } from 'node:fs'
import path from 'node:path'
import { describe, expect, it } from 'vitest'

const AGENTS = path.resolve(__dirname, '../..')

/** Each form, and its line count before Wave 3 (each held its own copy of the tab). */
const HOSTS = [
  ['create-agent-modal.tsx', 1071],
  ['agent-configuration-modal.tsx', 1916],
  ['agent-configuration.tsx', 995],
] as const

function sourceOf(file: string): string {
  return readFileSync(path.join(AGENTS, file), 'utf8')
}

describe('the agent forms share one Tools tab', () => {
  it.each(HOSTS)('%s renders AgentToolsPicker and keeps no copy of its own', (file) => {
    const source = sourceOf(file)

    expect(source).toContain("import { AgentToolsPicker } from './tools-picker/agent-tools-picker'")
    expect(source).toMatch(/<AgentToolsPicker\b[^>]*onChange=\{updateToolIds\}/)
    expect(source).not.toMatch(/\buseTools\(/)
    expect(source).not.toMatch(/No active tools/i)
    expect(source).not.toContain('ToolLogo')
  })

  it.each(HOSTS)('%s is shorter than with its own copy (%d lines)', (file, before) => {
    expect(sourceOf(file).split('\n').length).toBeLessThan(before)
  })

  it('an existing agent’s forms start from its assigned apps, ids chosen in one place', () => {
    for (const file of ['agent-configuration-modal.tsx', 'agent-configuration.tsx']) {
      expect(sourceOf(file)).toMatch(/<AgentToolsPicker\b[^>]*agentTools=\{agentTools\}/)
    }
    // The modal fills its whole form once, from one agent read, ticks included.
    expect(sourceOf('agent-configuration-modal.tsx')).toContain('assigned_tools: assignedToolIds(agent)')
  })

  it('the configuration page loads the ticks with their own guard, saves them and marks them saved', () => {
    const source = sourceOf('agent-configuration.tsx')

    expect(source).toContain('useAgentToolIds(agent, selectedAgentId)')
    expect(source).toContain('tool_ids: toolIds.ids')
    expect(source).toContain('toolIds.saved()')
    expect(source).toContain('toolIds.discard()')
  })

  it('the unused agent-tool-assignment component is gone', () => {
    expect(existsSync(path.join(AGENTS, 'agent-tool-assignment.tsx'))).toBe(false)
  })
})

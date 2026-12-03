/**
 * PRD-286 Wave 3 (US-301), PRD-290 §4.3 and US-113 — the agent page's Tools tab is the one agent screen that
 * draws the Tools picker (AgentToolsPicker), starting from the agent's assigned apps, with its ticks in the
 * page's settings form, which the page's Save sends as `tool_ids`. The three forms that drew it before are
 * deleted, and no file of the page keeps a copy of its own. The picker's behaviour is tested in
 * agent-tools-picker.test.tsx; the tab's in page/tabs/tools/__tests__/.
 */
import { existsSync, readFileSync, readdirSync } from 'node:fs'
import path from 'node:path'
import { describe, expect, it } from 'vitest'

const AGENTS = path.resolve(__dirname, '../..')
const PAGE = path.join(AGENTS, 'page')

/** Every .ts/.tsx source under a folder, tests left out. */
function sourcesUnder(dir: string): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const full = path.join(dir, entry.name)
    if (entry.isDirectory()) return entry.name === '__tests__' ? [] : sourcesUnder(full)
    return /\.tsx?$/.test(entry.name) ? [full] : []
  })
}

describe('the agent page shares the one Tools tab', () => {
  it("the Tools tab renders AgentToolsPicker on the agent's apps and the form's ticks", () => {
    const source = readFileSync(path.join(PAGE, 'tabs', 'tools-tab.tsx'), 'utf8')

    expect(source).toContain("import { AgentToolsPicker } from '@/components/agents/tools-picker/agent-tools-picker'")
    expect(source).toMatch(/<AgentToolsPicker\b[^>]*selectedIds=\{form\.assigned_tools\}/)
    expect(source).toMatch(/<AgentToolsPicker\b[^>]*onChange=\{updateToolIds\}/)
    expect(source).toMatch(/<AgentToolsPicker\b[^>]*agentTools=\{agentTools\}/)
  })

  it("the form starts from the agent's assigned apps and the page's Save sends them as tool_ids", () => {
    const model = readFileSync(path.join(PAGE, 'draft', 'settings-draft-model.ts'), 'utf8')

    expect(model).toContain('assigned_tools: assignedToolIds(agent.raw)')
    expect(model).toContain('tool_ids: form.assigned_tools')
  })

  it('no file of the page keeps a tool list of its own', () => {
    for (const file of sourcesUnder(PAGE)) {
      const source = readFileSync(file, 'utf8')
      expect(source, file).not.toMatch(/\buseTools\(/)
      expect(source, file).not.toMatch(/No active tools/i)
      expect(source, file).not.toContain('ToolLogo')
    }
  })

  it('the three old forms and the unused agent-tool-assignment component are deleted', () => {
    for (const file of ['create-agent-modal.tsx', 'agent-configuration-modal.tsx', 'agent-configuration.tsx', 'agent-tool-assignment.tsx']) {
      expect(existsSync(path.join(AGENTS, file)), file).toBe(false)
    }
  })
})

/**
 * PRD-287 US-303, PRD-290 §4.4 and US-113 — the agent page's Model tab is the one agent screen that draws the
 * model part (AgentModelField), bound to the model_config the page's Save sends. The three screens that drew
 * it before (the create popup, the configure popup, the Configuration tab) are deleted. The New agent form
 * draws no model and sends none: the create route gives a new agent the workspace's default model
 * (PRD-287 D23), which `new-agent-model.test.ts` and the backend's own tests prove. The part's behaviour is
 * tested in agent-model-field.test.tsx; the tab's in page/tabs/model/__tests__/.
 */
import { existsSync, readFileSync, readdirSync } from 'node:fs'
import path from 'node:path'
import { describe, expect, it } from 'vitest'

const AGENTS = path.resolve(__dirname, '..')
const PAGE = path.join(AGENTS, 'page')

function sourceOf(...parts: string[]): string {
  return readFileSync(path.join(...parts), 'utf8')
}

/** Every .ts/.tsx source under a folder, tests left out. */
function sourcesUnder(dir: string): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const full = path.join(dir, entry.name)
    if (entry.isDirectory()) return entry.name === '__tests__' ? [] : sourcesUnder(full)
    return /\.tsx?$/.test(entry.name) ? [full] : []
  })
}

describe('the agent page hosts the one model field (PRD-287 US-303, PRD-290 §4.4)', () => {
  it("the Model tab's API shape draws AgentModelField on the form's model_config", () => {
    const shape = sourceOf(PAGE, 'tabs', 'model', 'api-model-shape.tsx')
    const tab = sourceOf(PAGE, 'tabs', 'model-tab.tsx')

    expect(shape).toContain("import { AgentModelField } from '@/components/agents/agent-model-field'")
    expect(shape).toContain('<AgentModelField config={config} sessionAgent={false} onFieldChange={onChange} readOnly={!canEdit} />')
    expect(tab).toContain('<ApiModelShape config={form.model_config} canEdit={canEdit} onChange={setModelConfig} />')
  })

  it("the page's Save sends that model_config through the model-config call", () => {
    expect(sourceOf(PAGE, 'draft', 'settings-draft.tsx')).toMatch(/updateModel\.mutateAsync\(\{ agentId, modelConfig: \{ \.\.\.form\.model_config \} \}\)/)
  })

  it('no file of the page keeps the old picker or a fallback control', () => {
    for (const file of sourcesUnder(PAGE)) {
      const source = readFileSync(file, 'utf8')
      expect(source, file).not.toContain('ModelSelector')
      expect(source, file).not.toContain('model-selector')
      expect(source, file).not.toMatch(/fallback model/i)
      expect(source, file).not.toContain('fallback_model_id')
      expect(source, file).not.toMatch(/\buseModels\(/)
    }
  })

  it('the New agent form draws no model field and names no model', () => {
    for (const file of sourcesUnder(path.join(PAGE, 'new-agent'))) {
      const source = readFileSync(file, 'utf8')
      expect(source, file).not.toContain('AgentModelField')
      expect(source, file).not.toContain('model_config:')
    }
  })

  it('the old picker and the three screens that drew the field are deleted', () => {
    for (const file of ['model-selector.tsx', 'create-agent-modal.tsx', 'agent-configuration-modal.tsx', 'agent-configuration.tsx']) {
      expect(existsSync(path.join(AGENTS, file)), file).toBe(false)
    }
  })
})

/**
 * PRD-287 US-303 — the three agent screens (create, the configure popup, the configure page) draw
 * the one model part (AgentModelField), bound to the model_config each one saves, with the session
 * agent read from its runtime. The old picker and both "Fallback Model" controls are gone, and each
 * file is shorter than it was with its own picker. The part's behaviour is tested in
 * agent-model-field.test.tsx.
 */
import { existsSync, readFileSync } from 'node:fs'
import path from 'node:path'
import { describe, expect, it } from 'vitest'

const AGENTS = path.resolve(__dirname, '..')

/** Each screen, its line count before US-303, how it draws the field, and the save of the same state. */
const HOSTS = [
  {
    file: 'create-agent-modal.tsx',
    before: 1018,
    field: "<AgentModelField config={modelConfig} sessionAgent={runtimeFields.runtime === 'cli'} onFieldChange={handleModelConfigChange} />",
    save: /agentId: newAgent\.id,\s+modelConfig\s/,
  },
  {
    file: 'agent-configuration-modal.tsx',
    before: 1869,
    field: "<AgentModelField config={formData.model_config} sessionAgent={normalizeRuntimeFields(formData).runtime === 'cli'} onFieldChange={updateModelConfig} />",
    save: /modelConfig: formData\.model_config\s/,
  },
  {
    file: 'agent-configuration.tsx',
    before: 945,
    field: '<AgentModelField config={modelConfigData} sessionAgent={isCliAgent} onFieldChange={handleModelConfigChange} />',
    save: /modelConfig: modelConfigData\s/,
  },
] as const

function sourceOf(file: string): string {
  return readFileSync(path.join(AGENTS, file), 'utf8')
}

describe('the agent screens draw the one model field (PRD-287 US-303)', () => {
  it.each(HOSTS)('$file draws AgentModelField on the model_config it saves', ({ file, field, save }) => {
    const source = sourceOf(file)

    expect(source).toContain("import { AgentModelField } from './agent-model-field'")
    expect(source).toContain(field)
    expect(source).toMatch(save)
  })

  it.each(HOSTS)('$file keeps no old picker and no fallback control', ({ file }) => {
    const source = sourceOf(file)

    expect(source).not.toContain('ModelSelector')
    expect(source).not.toContain('model-selector')
    expect(source).not.toMatch(/fallback model/i)
    expect(source).not.toContain('fallback_model_id')
    expect(source).not.toMatch(/\buseModels\(/)
  })

  it.each(HOSTS)('$file is shorter than with its own picker', ({ file, before }) => {
    expect(sourceOf(file).split('\n').length).toBeLessThan(before)
  })

  it('the old picker is deleted', () => {
    expect(existsSync(path.join(AGENTS, 'model-selector.tsx'))).toBe(false)
  })
})

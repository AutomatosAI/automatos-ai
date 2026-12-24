import { describe, it, expect } from 'vitest'
import { readFileSync } from 'fs'
import path from 'path'

// PRD-154 S10 — agent-skill assignment in api-client hit the dead pre-v1
// /api/skills/agents/* router (404). The Agents page assigns skills through
// use-skills-api, on the live /api/v1/skills/agents/{id}/skills.

describe('S10 agent-skill assignment → /api/v1/skills', () => {
  it('drops the dead pre-v1 /api/skills/agents path', () => {
    const src = readFileSync(path.resolve(__dirname, '..', '..', 'lib', 'api-client.ts'), 'utf8')
    expect(src).not.toContain('/api/skills/agents')
  })
})

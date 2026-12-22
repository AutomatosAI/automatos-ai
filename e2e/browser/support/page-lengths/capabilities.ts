import type { Page } from '@playwright/test'
import { answerRead, type JsonObject } from './answers'
import { AGENTS_ANSWER, cycle, many } from './sample'

// PRD-315 fix 6.4: an agent's Capabilities in a workspace with 117 skills and 9 plugins, of which this agent has 12
// skills and 3 plugins on. The page was 9.3 screens long when every row was drawn.

const SKILLS = 117
const SKILLS_ON = 12
const PLUGINS = 9
const PLUGINS_ON = 3
/** What each list says beside its title (`onOf`, agents/page/tabs/capabilities/capabilities-copy.ts). */
export const SKILLS_ON_LINE = `${SKILLS_ON} on of ${SKILLS}`
export const PLUGINS_ON_LINE = `${PLUGINS_ON} on of ${PLUGINS}`

const AGENT = AGENTS_ANSWER[0]
export const CAPABILITIES_PATH = `/agents/${AGENT.id}/capabilities`

const SKILL_NAMES = ['Weekly summary', 'Price check', 'Polite reply', 'Meeting notes', 'Invoice reading', 'Launch checklist'] as const
const PLUGIN_NAMES = ['Contract reader', 'Slide maker', 'Table tools'] as const
const CATEGORIES = ['writing', 'research', 'operations'] as const

/** `GET /api/workspaces/{id}/skills` (orchestrator/api/workspace_skills.py), the fields the page reads. */
function skill(index: number): JsonObject {
  return {
    skill_id: index + 1, name: `${cycle(SKILL_NAMES, index)} ${index + 1}`, skill_version: '1.0.0',
    description: 'Says what to read first, how to put the points in order, and what to leave out of the answer.',
    category: cycle(CATEGORIES, index), skill_source: null, estimated_tokens: 900 + index,
  }
}

/** `GET /api/workspaces/{id}/plugins` (orchestrator/api/workspace_plugins.py), the fields the page reads. */
function plugin(index: number): JsonObject {
  return {
    plugin_id: `sample-plugin-${index + 1}`, name: `${cycle(PLUGIN_NAMES, index)} ${index + 1}`, version: '1.2.0',
    description: 'Reads the files you give it and answers with the points that matter, each with its page.',
    category_name: cycle(CATEGORIES, index), security_status: 'safe', skills_count: 4, commands_count: 2,
    token_estimate: 3_200,
  }
}

const SKILL_ROWS = many(SKILLS, skill)
const PLUGIN_ROWS = many(PLUGINS, plugin)

/** The address holds the workspace's id. */
const WORKSPACE_SKILLS = /^\/api\/workspaces\/[^/]+\/skills$/
const WORKSPACE_PLUGINS = /^\/api\/workspaces\/[^/]+\/plugins$/

export async function answerCapabilities(page: Page): Promise<void> {
  const agentPath = `/api/agents/${AGENT.id}`
  await answerRead(page, agentPath, AGENT)
  await answerRead(page, `${agentPath}/model-config`, {})
  await answerRead(page, WORKSPACE_SKILLS, { items: SKILL_ROWS, marketplace_total: SKILLS })
  await answerRead(page, WORKSPACE_PLUGINS, { items: PLUGIN_ROWS })
  await answerRead(page, `${agentPath}/skills`, { data: SKILL_ROWS.slice(0, SKILLS_ON).map((row) => ({ id: row.skill_id })) })
  await answerRead(page, `${agentPath}/plugins`, {
    items: PLUGIN_ROWS.slice(0, PLUGINS_ON).map((row) => ({ plugin_id: row.plugin_id })),
  })
}

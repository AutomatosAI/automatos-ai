import type { Page } from '@playwright/test'
import { answerRead, type JsonObject } from './answers'
import { cycle, hoursFromNow, many } from './sample'

// PRD-315 fix 6.1: 117 skills for Agents > Skills, as many as the page was 10.6 screens long with.

const SKILLS = 117
/** The rows drawn before Show more (LIST_PAGE_SIZE, components/shared/fold/show-more.tsx). */
export const SKILLS_SHOWN = 20
const SKILL_NAMES = ['Weekly summary', 'Price check', 'Polite reply', 'Meeting notes', 'Invoice reading', 'Launch checklist'] as const
const CATEGORIES = ['writing', 'research', 'operations'] as const
/** One skill in this many was made in the workspace; the others came from the marketplace. */
const MADE_HERE_EVERY = 5
/** One skill in this many is used by agents. */
const IN_USE_EVERY = 3

/** `GET /api/workspaces/{id}/skills` (orchestrator/api/workspace_skills.py), one item. */
function skill(index: number): JsonObject {
  return {
    skill_id: index + 1, name: `${cycle(SKILL_NAMES, index)} ${index + 1}`,
    description: 'Says what to read first, how to put the points in order, and what to leave out of the answer.',
    category: cycle(CATEGORIES, index), skill_version: '1.0.0', tags: ['weekly'], estimated_tokens: 900 + index,
    skill_source: null, enabled_at: hoursFromNow(-24 * (index + 1)),
    origin: index % MADE_HERE_EVERY === 0 ? 'workspace' : 'marketplace', forked_from_skill_id: null,
    assigned_agent_count: index % IN_USE_EVERY === 0 ? 2 : 0,
  }
}

/** The address holds the workspace's id. */
const WORKSPACE_SKILLS = /^\/api\/workspaces\/[^/]+\/skills$/

export async function answerSkills(page: Page): Promise<void> {
  await answerRead(page, WORKSPACE_SKILLS, { items: many(SKILLS, skill), marketplace_total: SKILLS })
}

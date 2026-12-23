/**
 * PRD-291 §4.2 — the head's lines under the name: the job title and category, and the model line in mono.
 * An API agent's line is its stored model and provider (PRD-287's words, "<model> on <provider>"); a session
 * agent's names the CLI it runs as, since its model is set where the session runs.
 */
import { runtimeBadge } from '@/components/agents/runtime-section'
import { routeText } from '@/components/models/model-copy'
import { getAgentCategoryDisplay } from '@/lib/agent-constants'
import { DEFAULT_MODEL_NAME } from '../model-name'
import { SESSION_MODEL_PREFIX } from './agent-page-copy'
import type { PageAgent } from './agent-page-types'

function str(value: unknown): string {
  return typeof value === 'string' ? value : ''
}

/** "Accounts payable clerk · Finance", or the category alone without a job title. */
export function roleLineOf(agent: PageAgent): string {
  const category = getAgentCategoryDisplay(agent)
  return agent.job_title.trim() ? `${agent.job_title.trim()} · ${category}` : category
}

/** The model line: the stored model and its provider, or "Default model" when the agent names none. */
export function modelLineOf(agent: PageAgent): string {
  const session = runtimeBadge(agent.configuration)
  if (session) return `${SESSION_MODEL_PREFIX} · ${session.text}`
  const modelId = str(agent.agent_model_config?.model_id)
  if (!modelId) return DEFAULT_MODEL_NAME
  return routeText(modelId, str(agent.agent_model_config?.provider))
}

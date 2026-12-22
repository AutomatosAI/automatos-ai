// PRD-315 section 6: what the sample answers share. Every name here is invented.

const MINUTE_MS = 60_000
export const HOUR_MS = 60 * MINUTE_MS

/** One moment for every sample, so "an hour ago" means the same in each answer. */
const NOW = Date.now()

/** `hours` from now (minus: before now), as the backend writes a time. */
export function hoursFromNow(hours: number): string {
  return new Date(NOW + hours * HOUR_MS).toISOString()
}

/** `count` things, each made from its place in the list. */
export function many<T>(count: number, make: (index: number) => T): readonly T[] {
  return Array.from({ length: count }, (_, index) => make(index))
}

/** The item at `index`, starting again at the end of the list. */
export function cycle<T>(items: readonly T[], index: number): T {
  return items[index % items.length]
}

interface SampleAgent {
  readonly id: number
  readonly name: string
}

const AGENT_JOBS = [
  'Sales researcher', 'Report writer', 'Inbox sorter', 'Invoice checker', 'Release note writer', 'Customer replies',
  'Market watcher', 'Meeting planner',
] as const
const TEAMS = ['North', 'South', 'East', 'West', 'Central'] as const
const AGENT_COUNT = AGENT_JOBS.length * TEAMS.length

/** 40 agents: eight jobs in five teams. */
export const SAMPLE_AGENTS: readonly SampleAgent[] = many(AGENT_COUNT, (index) => ({
  id: index + 1,
  name: `${cycle(AGENT_JOBS, index)}, ${TEAMS[Math.floor(index / AGENT_JOBS.length)]}`,
}))

export const SAMPLE_TICKET_TITLES = [
  'Compare the three supplier quotes', 'Draft the winter newsletter', 'Answer the overdue invoice thread',
  'Sum up last week of support tickets', 'Check the price page for mistakes', 'List five competitor launches',
  'Prepare the Monday report', 'Tidy the shared contact list', 'Translate the welcome email',
  'Find venues for the spring event', 'Update the product questions page', 'Review the refund wording',
] as const

/** `AgentResponse` (orchestrator/core/models/core.py): `GET /api/agents/`, which the menu and the pickers read. */
export const AGENTS_ANSWER = SAMPLE_AGENTS.map((agent, index) => ({
  id: agent.id,
  public_id: null,
  name: agent.name,
  description: 'Reads the sources you picked, writes a short summary and leaves it for review.',
  job_title: 'Analyst',
  team: TEAMS[Math.floor(index / AGENT_JOBS.length)],
  reports_to_id: null,
  agent_type: 'custom',
  status: index % 5 === 4 ? 'inactive' : 'active',
  configuration: {},
  performance_metrics: {},
  tags: ['weekly'],
  created_at: hoursFromNow(-24 * (index + 1)),
  updated_at: hoursFromNow(-index),
  created_by: null,
  skills: [],
  tools: [],
  plugins: [],
  agent_model_config: null,
  model_usage_stats: null,
  is_system_agent: false,
  slug: null,
  required_role: null,
  marketplace_category: null,
  session_tool_gaps: null,
  unavailable: null,
}))

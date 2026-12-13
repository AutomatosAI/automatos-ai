/**
 * EXP-022 (IDEA-030 + IDEA-041) — pure helpers for inline A2UI 1.0 chat artifacts:
 *   1. Valid A2UI 1.0 PageMessage builders bound to core's real named reads
 *      (`cost.tracker`, `agent.performance`, `board.stats`, `deliverables.recent`).
 *   2. In-place chart kind switching (`bar` | `line` | `area` | `parts`).
 *   3. Collision-free merging of a chat artifact's tiles & feeds into an existing dashboard.
 */
import type { PageComponent, PageMessage } from './types'

export const A2UI_CATALOG_ID = 'https://automatos.app/a2ui/catalogs/pages/v1/catalog.json'
export type ChartKind = 'bar' | 'line' | 'area' | 'parts'

export interface ChatArtifactSpec {
  readonly id: string
  readonly title: string
  readonly describedAs: string
  readonly document: PageMessage
}

export interface GrillOption {
  readonly label: string
  readonly rationale?: string
  readonly recommended?: boolean
}

export interface GrillQuestion {
  readonly id: string
  readonly prompt: string
  readonly isMultiSelect?: boolean
  readonly options: readonly GrillOption[]
}

export interface GrillAnswer {
  readonly questionId: string
  readonly prompt: string
  readonly selected: readonly string[]
  readonly otherText?: string
}

function makeDoc(
  surfaceId: string,
  components: readonly PageComponent[],
  feeds: Readonly<Record<string, unknown>>,
): PageMessage {
  return {
    version: '1.0',
    createSurface: {
      surfaceId,
      catalogId: A2UI_CATALOG_ID,
      components,
      metadata: { extensions: { app_automatos_feeds: feeds } },
    },
  }
}

/** 30-day LLM spend + daily trend + top agents by cost (reads core `cost.tracker`). */
export function buildSpendArtifact(kind: ChartKind = 'area'): ChatArtifactSpec {
  const feeds = {
    spend_total: {
      source: { kind: 'automatos', read: 'cost.tracker', params: { period: '30d' } },
      shape: { kind: 'value', field: '/total_cost' },
    },
    spend_change: {
      source: { kind: 'automatos', read: 'cost.tracker', params: { period: '30d' } },
      shape: { kind: 'value', field: '/change_pct' },
    },
    spend_daily: {
      source: { kind: 'automatos', read: 'cost.tracker', params: { period: '30d' } },
      shape: {
        kind: 'series',
        rows: '/daily_trend',
        x: { field: '/date' },
        y: { agg: 'sum', field: '/cost' },
      },
    },
    spend_by_agent: {
      source: { kind: 'automatos', read: 'cost.tracker', params: { period: '30d' } },
      shape: {
        kind: 'series',
        rows: '/top_agents',
        x: { field: '/name' },
        y: { agg: 'sum', field: '/cost' },
      },
    },
  }
  const components: PageComponent[] = [
    { id: 'root', component: 'Stack', children: ['total_spend', 'daily_chart', 'agent_chart'] },
    {
      id: 'total_spend',
      component: 'Stat',
      label: '30-day LLM spend',
      value: { '@path': '/feeds/spend_total/data/value' },
      change: { '@path': '/feeds/spend_change/data/value' },
      changeLabel: 'vs prior 30d',
      good: 'down',
      format: { style: 'currency', currency: 'USD', digits: 2 },
      feed: 'spend_total',
      width: 'third',
    },
    {
      id: 'daily_chart',
      component: 'Chart',
      label: 'Daily spend trend (30d)',
      kind,
      series: [{ label: 'USD', points: { '@path': '/feeds/spend_daily/data/points' } }],
      format: { style: 'currency', currency: 'USD', digits: 3 },
      feed: 'spend_daily',
      width: 'two-thirds',
    },
    {
      id: 'agent_chart',
      component: 'Chart',
      label: 'Top agents by cost',
      kind: kind === 'parts' ? 'parts' : 'bar',
      series: [{ label: 'Cost (USD)', points: { '@path': '/feeds/spend_by_agent/data/points' } }],
      format: { style: 'currency', currency: 'USD', digits: 3 },
      feed: 'spend_by_agent',
      width: 'full',
    },
  ]
  return {
    id: 'chat_spend_30d',
    title: '30-day LLM spend & top agents',
    describedAs: 'Show 30-day LLM spend trend and top agents by cost',
    document: makeDoc('chat_spend_30d', components, feeds),
  }
}

/** Weekly agent performance + deliverables snapshot (reads `agent.performance` + `deliverables.recent`). */
export function buildWeeklyPerformanceArtifact(kind: ChartKind = 'bar'): ChatArtifactSpec {
  const feeds = {
    tasks_done: {
      source: { kind: 'automatos', read: 'agent.performance', params: { period: '7d' } },
      shape: { kind: 'sum', rows: '/agents', field: '/tasks_completed' },
    },
    agents_active: {
      source: { kind: 'automatos', read: 'agent.performance', params: { period: '7d' } },
      shape: { kind: 'count', rows: '/agents' },
    },
    deliverables_total: {
      source: { kind: 'automatos', read: 'deliverables.recent', params: { period: '7d' } },
      shape: { kind: 'value', field: '/total' },
    },
    done_by_agent: {
      source: { kind: 'automatos', read: 'agent.performance', params: { period: '7d' } },
      shape: {
        kind: 'series',
        rows: '/agents',
        x: { field: '/name' },
        y: { agg: 'sum', field: '/tasks_completed' },
      },
    },
    latest_deliverables: {
      source: { kind: 'automatos', read: 'deliverables.recent', params: { period: '7d' } },
      shape: {
        kind: 'table',
        rows: '/latest',
        limit: 5,
        columns: [
          { key: 'title', field: '/title' },
          { key: 'kind', field: '/artifact_type' },
          { key: 'made', field: '/created_at' },
        ],
      },
    },
  }
  const components: PageComponent[] = [
    { id: 'root', component: 'Stack', children: ['stat_done', 'stat_agents', 'stat_deliv', 'perf_chart', 'deliv_table'] },
    {
      id: 'stat_done',
      component: 'Stat',
      label: 'Tasks done (7d)',
      value: { '@path': '/feeds/tasks_done/data/value' },
      feed: 'tasks_done',
      width: 'third',
    },
    {
      id: 'stat_agents',
      component: 'Stat',
      label: 'Agents active',
      value: { '@path': '/feeds/agents_active/data/value' },
      feed: 'agents_active',
      width: 'third',
    },
    {
      id: 'stat_deliv',
      component: 'Stat',
      label: 'Deliverables (7d)',
      value: { '@path': '/feeds/deliverables_total/data/value' },
      feed: 'deliverables_total',
      width: 'third',
    },
    {
      id: 'perf_chart',
      component: 'Chart',
      label: 'Tasks completed by agent',
      kind,
      series: [{ label: 'Tasks', points: { '@path': '/feeds/done_by_agent/data/points' } }],
      feed: 'done_by_agent',
      width: 'half',
    },
    {
      id: 'deliv_table',
      component: 'Table',
      label: 'Latest deliverables',
      columns: [
        { key: 'title', label: 'Title' },
        { key: 'kind', label: 'Kind' },
        { key: 'made', label: 'Made', format: { style: 'datetime' } },
      ],
      rows: { '@path': '/feeds/latest_deliverables/data/rows' },
      limit: 5,
      feed: 'latest_deliverables',
      width: 'half',
    },
  ]
  return {
    id: 'chat_weekly_perf',
    title: 'Weekly agent performance & deliverables',
    describedAs: 'Show weekly agent performance and latest deliverables',
    document: makeDoc('chat_weekly_perf', components, feeds),
  }
}

/** Return a copy of `doc` with every `Chart` component's `kind` updated to `kind`. */
export function switchChartKind(doc: PageMessage, kind: ChartKind): PageMessage {
  const components = doc.createSurface.components.map((comp) =>
    comp.component === 'Chart' ? { ...comp, kind } : comp,
  )
  return {
    version: '1.0',
    createSurface: {
      ...doc.createSurface,
      components,
    },
  }
}

function rewriteFeedPaths(value: unknown, feedMap: Readonly<Record<string, string>>): unknown {
  if (typeof value === 'string') {
    for (const [oldKey, newKey] of Object.entries(feedMap)) {
      const prefix = `/feeds/${oldKey}/`
      if (value.startsWith(prefix)) return `/feeds/${newKey}/${value.slice(prefix.length)}`
    }
    return value
  }
  if (Array.isArray(value)) return value.map((item) => rewriteFeedPaths(item, feedMap))
  if (value && typeof value === 'object') {
    return Object.fromEntries(
      Object.entries(value as Record<string, unknown>).map(([k, v]) => [k, rewriteFeedPaths(v, feedMap)]),
    )
  }
  return value
}

/**
 * Append all top-level tiles and feeds from `artifact` into `existing`,
 * prefixing colliding component IDs and feed keys cleanly (a2ui IDs allow `[a-z][a-z0-9_]{0,31}`).
 */
export function mergeArtifactIntoDashboard(
  existing: PageMessage,
  artifact: PageMessage,
  prefix = 'c1',
): PageMessage {
  const existingIds = new Set(existing.createSurface.components.map((c) => c.id))
  const existingFeeds =
    ((existing.createSurface.metadata as Record<string, unknown> | undefined)?.extensions as
      | Record<string, unknown>
      | undefined)?.app_automatos_feeds as Record<string, unknown> | undefined
  const artifactFeeds =
    ((artifact.createSurface.metadata as Record<string, unknown> | undefined)?.extensions as
      | Record<string, unknown>
      | undefined)?.app_automatos_feeds as Record<string, unknown> | undefined

  const mergedFeeds: Record<string, unknown> = { ...(existingFeeds ?? {}) }
  const feedMap: Record<string, string> = {}
  for (const [key, def] of Object.entries(artifactFeeds ?? {})) {
    let target = key
    let counter = 1
    while (target in mergedFeeds) {
      target = `${prefix}_${key}`.slice(0, 28) + (counter > 1 ? `_${counter}` : '')
      counter += 1
    }
    feedMap[key] = target
    mergedFeeds[target] = def
  }

  const idMap: Record<string, string> = {}
  const addedComponents: PageComponent[] = []
  const artifactRoot = artifact.createSurface.components.find((c) => c.id === 'root')
  const artifactRootChildren = Array.isArray(artifactRoot?.children) ? (artifactRoot.children as string[]) : []

  for (const comp of artifact.createSurface.components) {
    if (comp.id === 'root') continue
    let newId = comp.id
    let counter = 1
    while (existingIds.has(newId)) {
      newId = `${prefix}_${comp.id}`.slice(0, 28) + (counter > 1 ? `_${counter}` : '')
      counter += 1
    }
    existingIds.add(newId)
    idMap[comp.id] = newId
    const rewritten = rewriteFeedPaths(comp, feedMap) as Record<string, unknown>
    const nextFeed = typeof rewritten.feed === 'string' && feedMap[rewritten.feed] ? feedMap[rewritten.feed] : rewritten.feed
    addedComponents.push({
      ...rewritten,
      id: newId,
      ...(nextFeed !== undefined ? { feed: nextFeed } : {}),
    } as PageComponent)
  }

  const remappedAdded = addedComponents.map((comp) => {
    if (!Array.isArray(comp.children)) return comp
    return { ...comp, children: (comp.children as string[]).map((cid) => idMap[cid] ?? cid) }
  })

  const newChildIds = artifactRootChildren.map((cid) => idMap[cid] ?? cid)
  const mergedComponents = existing.createSurface.components.map((comp) => {
    if (comp.id !== 'root') return comp
    const currentChildren = Array.isArray(comp.children) ? (comp.children as string[]) : []
    return { ...comp, children: [...currentChildren, ...newChildIds] }
  })

  return {
    version: '1.0',
    createSurface: {
      surfaceId: existing.createSurface.surfaceId,
      catalogId: existing.createSurface.catalogId,
      components: [...mergedComponents, ...remappedAdded],
      metadata: {
        ...(existing.createSurface.metadata ?? {}),
        extensions: {
          ...(((existing.createSurface.metadata as Record<string, unknown> | undefined)?.extensions as
            | Record<string, unknown>
            | undefined) ?? {}),
          app_automatos_feeds: mergedFeeds,
        },
      },
    },
  }
}

/** Sample 3-question IDEA-041 Grill-Me interview for the live browser spike. */
export const SAAS_LAUNCH_GRILL_QUESTIONS: readonly GrillQuestion[] = [
  {
    id: 'trial_cap',
    prompt: 'How should we protect SaaS free-trial LLM spend instead of the 2,500-credit global daily cap?',
    options: [
      {
        label: 'Per-account $5 cap + IP/domain velocity rate limit',
        rationale: 'Stops abuse without silently locking out legitimate signups after 5 users/day.',
        recommended: true,
      },
      {
        label: 'Require a card on file ($0 auth) before trial credits unlock',
        rationale: 'Strongest fraud barrier, but adds signup friction for SMB owners.',
      },
      {
        label: 'Raise global daily cap to 50,000 credits ($500/day)',
        rationale: 'Fastest config-only stopgap while velocity limits are built.',
      },
    ],
  },
  {
    id: 'chat_a2ui_scope',
    prompt: 'Which inline A2UI surfaces should ship in Wave 1 of A2UI-in-Chat?',
    isMultiSelect: true,
    options: [
      {
        label: 'Read-only Stat / Chart / Table cards + "Add to a dashboard"',
        rationale: 'Reuses 100% of PRD-300 DashboardSurface and live feeds.',
        recommended: true,
      },
      {
        label: 'Interactive "Grill-Me" Decision Interview cards (IDEA-041)',
        rationale: 'Shares the exact same a2ui_surface@1 turn-part host.',
        recommended: true,
      },
      {
        label: 'Inline editable form mutations (write actions)',
        rationale: 'Defer to Wave 2 so Wave 1 stays read-only + decision capture.',
      },
    ],
  },
  {
    id: 'cli_default_channel',
    prompt: 'What should be the primary install command shown in Studio for automatos-cli?',
    options: [
      {
        label: 'Homebrew (brew install automatosai/tap/automatos) with pipx fallback',
        rationale: 'Zero Python prerequisite on macOS/Linux; fastest SaaS onboarding.',
        recommended: true,
      },
      {
        label: 'uvx --from automatos-cli automatos (ephemeral)',
        rationale: 'Great for CI and uv users, requires uv installed first.',
      },
    ],
  },
]

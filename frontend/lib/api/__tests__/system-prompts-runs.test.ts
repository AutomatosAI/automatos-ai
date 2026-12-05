/**
 * PRD-294 US-203 (§4.5) — a prompt's test runs are read and started through apiClient under
 * `/api/admin/prompts/{id}/runs`: the estimate (GET, the draft as `version_id`), a start (POST, the draft in the
 * body), the list (GET) and one run (GET); the answer is handed back as it came, with the name of the person who
 * started it (`started_by_name`, null for the system). A prompt's versions and its changes come back with the
 * names of the people who saved and made them (`created_by_name`, `made_by_name`).
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

const request = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ apiClient: { request } }))

import {
  estimateTestRun,
  getTestRun,
  listChanges,
  listTestRuns,
  listVersions,
  startTestRun,
  type PromptChange,
  type PromptTestEstimate,
  type PromptVersion,
  type PromptTestRun,
  type PromptTestRunSummary,
} from '../system-prompts'

const SUMMARY: PromptTestRunSummary = {
  id: 'r1',
  state: 'queued',
  draft_version_id: 'v2',
  draft_version_number: 2,
  live_version_id: 'v1',
  live_version_number: 1,
  route: { service: 'planner', provider: 'openai', model: 'model-a' },
  started_by: 7,
  started_by_name: 'Ana Silva',
  started_at: '2026-12-05T10:00:00',
  finished_at: null,
  error: null,
  cases_run: 0,
  answers_changed: 0,
  draft_passed: 0,
  draft_failed: 0,
  live_passed: 0,
  live_failed: 0,
  total_cost: 0,
}

const RUN: PromptTestRun = { ...SUMMARY, state: 'done', results: [] }

const ESTIMATE: PromptTestEstimate = {
  cases: 3,
  answer_calls: 6,
  judge_calls: 2,
  model_calls: 8,
  route: SUMMARY.route,
  judge_route: { service: 'orchestrator', provider: 'openai', model: 'judge-model' },
  estimated_cost: null,
  runs_used: 0,
  basis: 'No earlier finished test run of this prompt on model-a to estimate from, so no cost is given.',
}

afterEach(() => request.mockReset())

describe('test runs', () => {
  it('estimates a run of a draft, naming the draft in the query', async () => {
    request.mockResolvedValue(ESTIMATE)
    await expect(estimateTestRun('p1', 'v2')).resolves.toEqual(ESTIMATE)
    expect(request).toHaveBeenCalledWith('/api/admin/prompts/p1/runs/estimate?version_id=v2')
  })

  it('starts a run with the draft in the body', async () => {
    request.mockResolvedValue(SUMMARY)
    await expect(startTestRun('p1', 'v2')).resolves.toEqual(SUMMARY)
    expect(request).toHaveBeenCalledWith('/api/admin/prompts/p1/runs', {
      method: 'POST',
      body: JSON.stringify({ version_id: 'v2' }),
    })
  })

  it('lists a prompt’s runs', async () => {
    request.mockResolvedValue([SUMMARY])
    await expect(listTestRuns('p1')).resolves.toEqual([SUMMARY])
    expect(request).toHaveBeenCalledWith('/api/admin/prompts/p1/runs')
  })

  it('reads one run with its results', async () => {
    request.mockResolvedValue(RUN)
    await expect(getTestRun('p1', 'r1')).resolves.toEqual(RUN)
    expect(request).toHaveBeenCalledWith('/api/admin/prompts/p1/runs/r1')
  })
})

const VERSION: PromptVersion = {
  id: 'v2',
  version_number: 2,
  content: 'You plan Missions.',
  change_note: 'Shorter',
  status: 'draft',
  created_by: '7',
  created_by_name: 'Ana Silva',
  created_at: '2026-12-05T10:00:00',
  latest_run: SUMMARY,
}

const SEEDED: PromptVersion = {
  ...VERSION,
  id: 'v1',
  version_number: 1,
  created_by: 'system',
  created_by_name: null,
  latest_run: null,
}

const CHANGE: PromptChange = {
  id: 'ch1',
  action: 'make_live',
  from_version: 1,
  to_version: 2,
  reason: 'Shorter Tasks',
  made_by: 7,
  made_by_name: 'Ana Silva',
  made_at: '2026-12-05T10:05:00',
  without_test: false,
}

describe('who made it, by name', () => {
  it('hands back the name of the person who started a run, and null for the system', async () => {
    const bySystem: PromptTestRunSummary = { ...SUMMARY, id: 'r2', started_by: null, started_by_name: null }
    request.mockResolvedValue([SUMMARY, bySystem])
    const runs = await listTestRuns('p1')
    expect(runs.map((run) => run.started_by_name)).toEqual(['Ana Silva', null])
  })

  it('hands back the name of the person who saved each version, and null for a seeded one', async () => {
    request.mockResolvedValue([VERSION, SEEDED])
    const versions = await listVersions('p1')
    expect(request).toHaveBeenCalledWith('/api/admin/prompts/p1/versions')
    expect(versions.map((version) => version.created_by_name)).toEqual(['Ana Silva', null])
    expect(versions[0].latest_run?.started_by_name).toBe('Ana Silva')
  })

  it('hands back the name of the person who made a change', async () => {
    request.mockResolvedValue([CHANGE, { ...CHANGE, id: 'ch2', made_by: null, made_by_name: null }])
    const changes = await listChanges('p1')
    expect(request).toHaveBeenCalledWith('/api/admin/prompts/p1/changes')
    expect(changes.map((change) => change.made_by_name)).toEqual(['Ana Silva', null])
  })
})

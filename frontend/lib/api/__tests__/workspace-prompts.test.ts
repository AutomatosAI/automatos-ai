/**
 * PRD-307 §4.3 — a workspace's own prompts through apiClient: the address a prompt is named by, and the stored prompts'
 * calls going to that address when they are given it. A stored prompt's id still goes under /api/admin/prompts.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

const request = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ apiClient: { request } }))

import {
  addTestCase, compareVersions, deleteDraft, deleteTestCase, editTestCase, estimateTestRun, getTestRun, listChanges,
  listTestCases, listTestRuns, listVersions, makeLive, rollBack, saveDraft, startTestRun,
} from '../system-prompts'
import { AUTO_TARGET, getWorkspacePrompt, stepTarget, workspacePromptId } from '../workspace-prompts'

const CASE = { name: 'n', input: { message: 'hi' }, must_contain: ['x'], must_not_contain: [], expectation: null }
const PERSONA = '/api/workspace-prompts/agent_persona/12'

const asked = () => request.mock.calls.map(([path, init]) => `${init?.method ?? 'GET'} ${path}`)

afterEach(() => { request.mockReset() })

describe('a workspace prompt’s address', () => {
  it('names an agent, Auto and a Playbook’s step, with a step id made safe for an address', () => {
    expect(workspacePromptId('agent_persona', '12')).toBe(PERSONA)
    expect(workspacePromptId('agent_persona', AUTO_TARGET)).toBe('/api/workspace-prompts/agent_persona/auto')
    expect(workspacePromptId('playbook_step', stepTarget(7, 'gather the week'))).toBe(
      '/api/workspace-prompts/playbook_step/7%3Agather%20the%20week',
    )
  })

  it('is where every call of the stored prompts’ client goes when it is given', async () => {
    request.mockResolvedValue({})
    await getWorkspacePrompt(PERSONA)
    await listVersions(PERSONA)
    await listChanges(PERSONA)
    await saveDraft(PERSONA, 'Be brief.', null)
    await makeLive(PERSONA, 'v2', 'Shorter')
    await rollBack(PERSONA, 'v1', 'Back')
    await deleteDraft(PERSONA, 'v3')
    await compareVersions(PERSONA, 'v1', 'v2')
    await listTestCases(PERSONA)
    await addTestCase(PERSONA, CASE)
    await editTestCase(PERSONA, 'c1', CASE)
    await deleteTestCase(PERSONA, 'c1')
    await estimateTestRun(PERSONA, 'v2')
    await startTestRun(PERSONA, 'v2')
    await listTestRuns(PERSONA)
    await getTestRun(PERSONA, 'r1')

    expect(asked()).toEqual([
      `GET ${PERSONA}`, `GET ${PERSONA}/versions`, `GET ${PERSONA}/changes`, `POST ${PERSONA}/versions`,
      `POST ${PERSONA}/versions/v2/activate`, `POST ${PERSONA}/rollback`, `DELETE ${PERSONA}/versions/v3`,
      `GET ${PERSONA}/compare?base=v1&other=v2`, `GET ${PERSONA}/cases`, `POST ${PERSONA}/cases`, `PUT ${PERSONA}/cases/c1`,
      `DELETE ${PERSONA}/cases/c1`, `GET ${PERSONA}/runs/estimate?version_id=v2`, `POST ${PERSONA}/runs`,
      `GET ${PERSONA}/runs`, `GET ${PERSONA}/runs/r1`,
    ])
  })

  it('leaves a stored prompt’s calls where they were', async () => {
    request.mockResolvedValue([])
    await listVersions('p1')
    await getTestRun('p1', 'r1')
    expect(asked()).toEqual(['GET /api/admin/prompts/p1/versions', 'GET /api/admin/prompts/p1/runs/r1'])
  })
})

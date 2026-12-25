/** What the tests of the workflow screens share: answers as the server writes them, and the API that gives them. */
import type { ReactElement } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render } from '@testing-library/react'

import type { Picture, RunCard, Workflow, WorkflowRun, WorkflowRunRow } from '@/types/workflows'

const step = (id: string, kind: Picture['cards'][number]['kind'], title: string, row: number, after: string[], says: string): Picture['cards'][number] => ({
  id, kind, title, after, changes: false, unapproved: false, place: { row, column: 0 }, lines: [{ sort: 'does', parts: [{ text: says }, { fact: 'repo' }] }],
})

export const PICTURE: Picture = {
  head: {
    title: 'Take a change live', name: 'change-to-live', starts: 'A person starts it', about: [{ fact: 'repo' }, { text: '#' }, { fact: 'pull' }],
    facts: [{ name: 'repo', label: 'repo', kind: 'text', says: 'text' }, { name: 'pull', label: 'pull', kind: 'number', says: 'a number' }],
  },
  cards: [
    step('review', 'agent', 'Review the change', 0, [], 'Read '), step('approve', 'approval', 'Approve the change', 1, ['review'], 'For '),
    step('merge', 'check', 'Merge it', 2, ['approve'], 'Merge into '),
  ],
  arrows: [{ from: 'review', to: 'approve', through: [], maybe: false }, { from: 'approve', to: 'merge', through: [], maybe: true }],
}

export const ROW: WorkflowRunRow = {
  id: 'run-1', definition_id: 'flow-1', version: 1, title: 'Take a change live', about: 'acme/shop#12', state: 'running', outcome: null,
  started_at: '2026-12-25T01:00:00Z', ended_at: null, waiting_since: '2026-12-25T01:05:00Z', stuck: false,
  waits: [{ step: 'approve', title: 'Approve the change', why: 'Waiting for a yes from an owner or admin', since: '2026-12-25T01:05:00Z' }],
}

export const CARD: RunCard = {
  id: 7, step: 'approve', sort: 'approval', opened: '2026-12-25T01:05:00Z', from: 'an owner or admin', yours: true, why_not: null,
  covers: [{ says: 'Merge pull request 12 in acme/shop', does: null, inputs: [{ label: 'commit', value: 'abc123' }] }], does: null, says: null, error: null, gone: null, still_needed: 1,
  valid_for: 86_400, gives: [], found: [{ step: 'Review the change', by: 'Reviewer', found: [{ label: 'risk', value: 'low' }] }], stand_in: null, can_name_stand_in: false,
}

export const RUN: WorkflowRun = {
  ...ROW, latest_version: 1, mission_id: 'mission-1', started_by: 'Sam', picture: PICTURE,
  facts: [{ label: 'repo', value: 'acme/shop' }, { label: 'pull', value: 12 }],
  steps: {
    review: { state: 'done', ended: '2026-12-25T01:04:00Z', by: 'Reviewer', found: [{ label: 'risk', value: 'low' }], approvals: [] },
    approve: { state: 'waiting', why: 'Waiting for a yes from an owner or admin', since: '2026-12-25T01:05:00Z', by: null, found: [], approvals: [] },
    merge: { by: null, found: [], approvals: [] },
  },
  cards: [CARD], changed: [], people: [], paused_because: null,
}

export const WORKFLOW: Workflow = {
  id: 'flow-1', name: 'change-to-live', title: 'Take a change live', archived: false, version: 1, latest_version: 1, source: 'name: change-to-live', picture: PICTURE,
  versions: [{ version: 1, note: null, saved_at: '2026-12-25T00:50:00Z', saved_by: 'Sam', digest: 'd' }],
}

/** Draws ``screen`` with a fresh cache, and no second try at a failed read. */
export function show(screen: ReactElement) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } }, logger: { log: () => {}, warn: () => {}, error: () => {} } })
  return render(<QueryClientProvider client={client}>{screen}</QueryClientProvider>)
}

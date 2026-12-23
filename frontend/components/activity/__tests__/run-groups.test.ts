/**
 * PRD-315 4.1: which rows of the Activity list are one group, what the group says, and which runs are drawn under it.
 * Dates are built in the reader's own time zone, because the day of a group is the reader's.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ActivityFeedItem } from '@/hooks/use-activity-api'
import { FAILED_RUNS_SHOWN, failedWords, groupRuns, runTitle, runsUnder, runsWords, type RunGroup } from '../run-groups'

const DAY = 4
const at = (hour: number, minute = 0, day = DAY) => new Date(2026, 11, day, hour, minute).toISOString()

function run(id: string, startedAt: string | null, overrides: Partial<ActivityFeedItem> = {}): ActivityFeedItem {
  return {
    id, type: 'routine', name: 'Morning check', status: 'completed', started_at: startedAt, completed_at: null,
    duration_seconds: null, agent: null, agents: [], summary: '', source_id: '7', source_url: null, trigger: 'heartbeat',
    error_message: null, ...overrides,
  }
}

function onlyGroup(items: readonly ActivityFeedItem[], cut?: { newer: boolean; older: boolean }): RunGroup {
  const groups = groupRuns(items, cut).filter((entry): entry is RunGroup => entry.kind === 'group')
  expect(groups).toHaveLength(1)
  return groups[0]
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['Date'] })
  vi.setSystemTime(new Date(2026, 11, DAY, 15, 0))
})
afterEach(() => vi.useRealTimers())

describe('what is one group', () => {
  it("is a day's runs of one routine, where the newest of them was, with other rows between them", () => {
    const chat = run('chat-1', at(11), { type: 'chat', name: 'A chat', source_id: 'c1' })
    const entries = groupRuns([run('a', at(12, 27)), chat, run('b', at(10)), run('c', at(9))])
    expect(entries.map((entry) => entry.kind)).toEqual(['group', 'single'])
    expect((entries[0] as RunGroup).runs.map((item) => item.id)).toEqual(['a', 'b', 'c'])
    expect((entries[0] as RunGroup).latest.id).toBe('a')
  })

  it('keeps two routines, two Playbooks, and two days apart', () => {
    const entries = groupRuns([
      run('a1', at(12)), run('b1', at(11), { source_id: '8' }), run('p1', at(10), { type: 'recipe', source_id: '7' }),
      run('a2', at(9)), run('b2', at(8), { source_id: '8' }), run('p2', at(7), { type: 'recipe', source_id: '7' }),
      run('y1', at(23, 0, DAY - 1)), run('y2', at(22, 0, DAY - 1)),
    ])
    expect(entries.map((entry) => entry.kind === 'group' && entry.runs.map((item) => item.id))).toEqual([
      ['a1', 'a2'], ['b1', 'b2'], ['p1', 'p2'], ['y1', 'y2'],
    ])
  })

  it('leaves a routine that ran once, a ticket, a chat and a row with no time as they are', () => {
    const items = [
      run('once', at(12)),
      run('t1', at(11), { type: 'task', source_id: '5' }), run('t2', at(10), { type: 'task', source_id: '5' }),
      run('c1', at(9), { type: 'chat', source_id: '6' }), run('c2', at(8), { type: 'chat', source_id: '6' }),
      run('n1', null, { source_id: '9' }), run('n2', null, { source_id: '9' }),
    ]
    const entries = groupRuns(items)
    expect(entries.every((entry) => entry.kind === 'single')).toBe(true)
    expect(entries.map((entry) => entry.key)).toEqual(items.map((item) => item.id))
  })
})

describe('a failure in a group', () => {
  it('is counted on the row, and its run is drawn under the row while the group is closed', () => {
    const group = onlyGroup([run('a', at(12)), run('b', at(11), { status: 'failed' }), run('c', at(10))])
    expect(failedWords(group)).toBe('1 failed')
    expect(runsUnder(group, false).map((item) => item.id)).toEqual(['b'])
    expect(runsUnder(group, true).map((item) => item.id)).toEqual(['a', 'b', 'c'])
  })

  it('is not mentioned when nothing failed, and nothing is drawn under the closed row', () => {
    const group = onlyGroup([run('a', at(12)), run('b', at(11))])
    expect(failedWords(group)).toBeNull()
    expect(runsUnder(group, false)).toEqual([])
  })

  it('a routine that fails every time shows its newest failures, and says how many there were', () => {
    const failures = Array.from({ length: 8 }, (_, i) => run(`f${i}`, at(12 - i), { status: 'failed' }))
    const group = onlyGroup(failures)
    expect(failedWords(group)).toBe('8 failed')
    expect(runsUnder(group, false).map((item) => item.id)).toEqual(failures.slice(0, FAILED_RUNS_SHOWN).map((item) => item.id))
  })
})

describe('the words', () => {
  it.each([
    [DAY, '2 runs today, latest 12:27'],
    [DAY - 1, '2 runs yesterday, latest 12:27'],
    [DAY - 2, '2 runs on Wed 2 Dec, latest 12:27'],
  ])('say how many, the day and the latest time (day %i)', (day, words) => {
    expect(runsWords(onlyGroup([run('a', at(12, 27, day)), run('b', at(9, 0, day))]))).toBe(words)
  })

  it('say there may be more, only for the days the list was cut in', () => {
    const items = [run('a', at(12)), run('b', at(11)), run('y1', at(12, 0, DAY - 1)), run('y2', at(11, 0, DAY - 1))]
    const words = (cut: { newer: boolean; older: boolean }) => groupRuns(items, cut).map((entry) => runsWords(entry as RunGroup).split(' runs')[0])
    expect(words({ newer: false, older: true })).toEqual(['2', '2+'])
    expect(words({ newer: true, older: false })).toEqual(['2+', '2'])
    expect(words({ newer: false, older: false })).toEqual(['2', '2'])
  })

  it('leave out the latest time on a page the day did not begin on, and count its failures as at least', () => {
    const items = [run('a', at(12, 27)), run('b', at(11), { status: 'failed' })]
    const before = onlyGroup(items, { newer: true, older: false })
    expect(runsWords(before)).toBe('2+ runs today')
    expect(failedWords(before)).toBe('1+ failed')
    expect(runsWords(onlyGroup(items, { newer: false, older: true }))).toBe('2+ runs today, latest 12:27')
  })

  it("lead a run with its time, where its group's runs share a name", () => {
    expect(runTitle(run('a', at(12, 27)))).toBe('12:27 · Morning check')
  })
})

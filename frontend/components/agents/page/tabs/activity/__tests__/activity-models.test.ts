/**
 * PRD-291 §4.3 (US-104, D13, D17) — the Activity tab's pure helpers: the performance numbers it reads (and the
 * unmeasured ones it never reads), their formats, the feed rows' words and links, the asks' words and links, the
 * reports' summary, and the paging the sections share.
 */
import { describe, expect, it } from 'vitest'

import type { ActivityFeedItem } from '@/hooks/use-activity-api'
import type { AgentAsksPage } from '@/lib/rooms/types'
import { askDirectionWord, askStateWord, asksOf } from '../asks-model'
import { feedItemTitle, feedResultDot, feedResultWord, feedRowHref, feedTypeLabel } from '../feed-model'
import { hasMoreAfter, pageIndexes } from '../paging'
import {
  formatCompact, formatCost, formatCount, formatPercent, formatSeconds, readPerformance,
} from '../performance-model'
import { reportStatusDot, reportsPageFilters, summarizeReports } from '../reports-model'
import { nextAsksCursor } from '../use-agent-asks'

const ANSWER = {
  success_rate: 96.4,
  average_response_time: 3.8,
  total_tasks: 1284,
  completed_tasks: 1238,
  failed_tasks: 46,
  average_tokens_per_task: 3190,
  total_tokens_used: 4_100_000,
  total_cost: 38.2,
  total_requests: 2977,
  // The API no longer sends these three (US-304). They stay here: they are what "and nothing else" is proved against.
  uptime_percentage: 99.8,
  average_memory_usage: 0,
  average_cpu_usage: 0,
}

function feedItem(over: Partial<ActivityFeedItem>): ActivityFeedItem {
  return {
    id: 'routine-1', type: 'routine', name: 'Heartbeat', status: 'completed', started_at: null, completed_at: null,
    duration_seconds: null, agent: { id: 12, name: 'Ada', avatar_url: null }, agents: [], summary: '',
    source_id: '5', source_url: null, trigger: null, error_message: null, ...over,
  }
}

describe('readPerformance', () => {
  it('reads the measured numbers and nothing else', () => {
    const numbers = readPerformance(ANSWER)
    expect(numbers).toEqual({
      successRate: 96.4, tasksDone: 1238, averageResponseSeconds: 3.8, completed: 1238, failed: 46,
      totalTokens: 4_100_000, totalCost: 38.2, averageTokensPerTask: 3190, totalRequests: 2977,
    })
    expect(JSON.stringify(numbers)).not.toMatch(/99\.8|uptime|memory|cpu/i)
  })

  it('shows no success rate or response time for an agent that has run nothing', () => {
    const numbers = readPerformance({ ...ANSWER, total_tasks: 0, success_rate: 0, average_response_time: 0 })
    expect(numbers.successRate).toBeNull()
    expect(numbers.averageResponseSeconds).toBeNull()
    expect(numbers.averageTokensPerTask).toBeNull()
  })

  it('treats unmeasured zero or negative averages as null so they render as a dash', () => {
    const numbers = readPerformance({ ...ANSWER, total_tasks: 12, average_response_time: 0, average_tokens_per_task: 0 })
    expect(numbers.averageResponseSeconds).toBeNull()
    expect(numbers.averageTokensPerTask).toBeNull()
    expect(formatSeconds(numbers.averageResponseSeconds)).toBe('—')
    expect(formatCount(numbers.averageTokensPerTask)).toBe('—')

    const negative = readPerformance({ ...ANSWER, total_tasks: 12, average_response_time: -1, average_tokens_per_task: -5 })
    expect(negative.averageResponseSeconds).toBeNull()
    expect(negative.averageTokensPerTask).toBeNull()
  })

  it('reads a missing or non-numeric field, or a body that is no object, as null', () => {
    expect(readPerformance({ total_cost: '12' }).totalCost).toBeNull()
    expect(readPerformance(null).totalRequests).toBeNull()
  })
})

describe('the number formats', () => {
  it('formats each kind of number, and a missing one as a dash', () => {
    expect(formatPercent(96.4)).toBe('96.4%')
    expect(formatCount(1284)).toBe('1,284')
    expect(formatSeconds(3.8)).toBe('3.8 s')
    expect(formatCompact(4_100_000)).toBe('4.1M')
    expect(formatCompact(12_300)).toBe('12.3k')
    expect(formatCompact(950)).toBe('950')
    expect(formatCost(38.2)).toBe('$38.20')
    for (const format of [formatPercent, formatCount, formatSeconds, formatCompact, formatCost]) {
      expect(format(null)).toBe('—')
    }
  })
})

describe('the feed rows', () => {
  it('names a Playbook run "Playbook", never "recipe"', () => {
    expect(feedTypeLabel('recipe')).toBe('Playbook')
    expect(feedTypeLabel('routine')).toBe('Routine')
    expect(feedTypeLabel('task')).toBe('Ticket')
    expect(feedTypeLabel('chat')).toBe('Chat')
    expect(feedTypeLabel('something')).toBe('something')
  })

  it("titles a chat row with the chat's title and opens the chat as the rest of the app does (US-306)", () => {
    const chat = feedItem({ id: 'c-1', type: 'chat', name: 'Launch plan', source_id: 'c-1', source_url: '/chat/c-1' })
    expect(feedItemTitle(chat)).toBe('Launch plan')
    expect(feedRowHref(chat, 12)).toBe('/chat?chatId=c-1')
    expect(feedRowHref(feedItem({ type: 'chat', source_id: null }), 12)).toBeNull()
  })

  it("draws a chat the feed gave no link as plain text: a visitor conversation of someone else's", () => {
    const visitor = feedItem({ id: 'c-2', type: 'chat', name: 'Pricing question', source_id: 'c-2', source_url: null })
    expect(feedItemTitle(visitor)).toBe('Pricing question')
    expect(feedRowHref(visitor, 12)).toBeNull()
  })

  it("words a ticket's result in the board's words, else the run's status", () => {
    expect(feedResultWord({ status: 'failed', board_status: 'blocked' })).toBe('Blocked')
    expect(feedResultWord({ status: 'completed', board_status: null })).toBe('Completed')
    expect(feedResultWord({ status: 'odd' as ActivityFeedItem['status'] })).toBe('odd')
    expect(feedResultDot('failed')).toBe('bg-destructive')
    expect(feedResultDot('unknown')).toBe('bg-muted-foreground')
  })

  it('titles a ticket with its number', () => {
    expect(feedItemTitle({ number: '#0042', name: 'Pay run' })).toBe('#0042 · Pay run')
    expect(feedItemTitle({ number: null, name: 'Pay run' })).toBe('Pay run')
  })

  it('links each row type as the Command Center does', () => {
    expect(feedRowHref(feedItem({ id: 'task-9', type: 'task', source_id: '9' }), 12)).toBe('/command-center/board?task_id=9')
    expect(feedRowHref(feedItem({ id: 'recipe-77', type: 'recipe', source_id: '3' }), 12))
      .toBe('/activity/execution?id=77&recipeId=3')
    expect(feedRowHref(feedItem({ source_url: '/deliverables/explorer?path=a' }), 12)).toBe('/deliverables/explorer?path=a')
  })

  it('gives no link to a row that would open this very tab, or that opens nothing', () => {
    expect(feedRowHref(feedItem({ type: 'routine' }), 12)).toBeNull()
    expect(feedRowHref(feedItem({ type: 'task', source_id: null }), 12)).toBeNull()
  })
})

describe('the asks', () => {
  it('words the four states, and an unknown state as it is', () => {
    expect(['waiting', 'answered', 'refused', 'timed_out', 'lost'].map(askStateWord))
      .toEqual(['waiting', 'answered', 'refused', 'timed out', 'lost'])
  })

  it('says whether the agent asked or was asked', () => {
    expect(askDirectionWord('sent')).toBe('Asked')
    expect(askDirectionWord('received')).toBe('Asked by')
  })

  it('lists every page in order, each ask once', () => {
    const ask = (id: string) => ({
      id, direction: 'sent' as const, other: { type: 'agent' as const, id: 4, name: 'Ada' },
      room: { id: 'r1', title: 'Launch' }, state: 'waiting' as const, createdAt: null, answeredAt: null,
    })
    const pages: AgentAsksPage[] = [
      { asks: [ask('a'), ask('b')], hasMore: true, nextBefore: 'b' },
      { asks: [ask('b'), ask('c')], hasMore: false, nextBefore: null },
    ]
    expect(asksOf(pages).map((a) => a.id)).toEqual(['a', 'b', 'c'])
    expect(nextAsksCursor(pages[0])).toBe('b')
    expect(nextAsksCursor(pages[1])).toBeUndefined()
  })
})

describe('the reports', () => {
  it('counts OK, attention, the average grade and the ungraded', () => {
    const summary = summarizeReports([
      { status: 'ok', grade: 4 }, { status: 'ok', grade: 5 }, { status: 'warning', grade: null },
      { status: 'critical', grade: null }, { status: 'info', grade: 3 },
    ], 12)
    expect(summary).toEqual({ total: 12, ok: 2, attention: 2, averageGrade: '4.0', ungraded: 2 })
    expect(summarizeReports([{ status: 'ok', grade: null }], 1).averageGrade).toBeNull()
  })

  it('reads one page at a time, the first with the summary', () => {
    expect(reportsPageFilters(0)).toEqual({ period: '30d', limit: 10, offset: 0 })
    expect(reportsPageFilters(2)).toEqual({ period: '30d', limit: 10, offset: 20 })
    expect(reportStatusDot('nope')).toBe(reportStatusDot('info'))
  })
})

describe('paging', () => {
  it('draws one page per Show more, and offers more only while rows remain', () => {
    expect(pageIndexes(0)).toEqual([0])
    expect(pageIndexes(3)).toEqual([0, 1, 2])
    expect(hasMoreAfter(0, 20, 45)).toBe(true)
    expect(hasMoreAfter(40, 5, 45)).toBe(false)
    expect(hasMoreAfter(0, 0, 45)).toBe(false)
  })
})

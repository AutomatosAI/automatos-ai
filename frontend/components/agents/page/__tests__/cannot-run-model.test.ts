/** PRD-291 US-102, US-109 — why an agent cannot run, from both reads, its fixes, and the status word (D9). */
import { describe, expect, it } from 'vitest'

import type { AgentCannotRun, CannotRunRead } from '@/components/settings/models/agents/agent-move-types'
import { agentStatusOf, cannotRunIds, cannotRunReasons, mayMoveAgent } from '../cannot-run-model'

const CREDIT = "Can't run now: your AI credit ran out. Top up the AI provider account, or give the card to a CLI session agent."

function row(agentId: number, code: string, extra: Partial<AgentCannotRun> = {}): AgentCannotRun {
  return {
    agent_id: agentId, name: `Agent ${agentId}`, provider: 'openai', provider_label: 'OpenAI', model_id: 'gpt-old',
    is_auto: false, reason: { code, message: `Reason ${code}` }, fix: null, ...extra,
  }
}

function read(agents: AgentCannotRun[]): CannotRunRead {
  return { agents, total: agents.length, more: 0, listed_max: 50, running_by_fallback: [], limited: false }
}

const FIX = { provider: 'anthropic', provider_label: 'Anthropic', model_id: 'claude-x', display_name: 'Claude X' }
const editor = { canEdit: true, role: 'editor' as const }
const viewer = { canEdit: false, role: 'viewer' as const }

describe('cannotRunReasons', () => {
  it('has none for an agent that can run', () => {
    expect(cannotRunReasons({ id: 1, unavailable: null }, read([]), editor)).toEqual([])
  })

  it("gives today's reason in the server's words, with no button", () => {
    expect(cannotRunReasons({ id: 1, unavailable: CREDIT }, null, editor)).toEqual([
      { source: 'availability', code: 'unavailable', message: CREDIT, fixes: [] },
    ])
  })

  it("gives PRD-287's reason with its one-press fix for a person who may change agents", () => {
    const [reason] = cannotRunReasons({ id: 7, unavailable: null }, read([row(7, 'model_retired', { fix: FIX })]), editor)
    expect(reason.message).toBe('Reason model_retired')
    expect(reason.fixes).toEqual([
      { kind: 'move', label: 'Move to Claude X', ariaLabel: 'Move Agent 7 to Claude X on Anthropic', agentId: 7 },
    ])
  })

  it('offers a viewer no move, only the sentence', () => {
    const [reason] = cannotRunReasons({ id: 7, unavailable: null }, read([row(7, 'model_retired', { fix: FIX })]), viewer)
    expect(reason.fixes).toEqual([])
  })

  it("links a missing or refused key to the provider's block under Settings → Models", () => {
    const [reason] = cannotRunReasons({ id: 7, unavailable: null }, read([row(7, 'key_refused')]), viewer)
    expect(reason.fixes).toEqual([
      expect.objectContaining({ kind: 'link', href: '/settings?tab=models#model-provider-openai' }),
    ])
  })

  it('gives both reads, today’s first, and ignores other agents', () => {
    const reasons = cannotRunReasons({ id: 7, unavailable: CREDIT }, read([row(8, 'not_callable'), row(7, 'outside_limit')]), editor)
    expect(reasons.map((r) => r.code)).toEqual(['unavailable', 'outside_limit'])
  })
})

describe('mayMoveAgent', () => {
  it("needs agents:update, and for Auto's fix an owner or admin", () => {
    expect(mayMoveAgent({ is_auto: false }, editor)).toBe(true)
    expect(mayMoveAgent({ is_auto: false }, viewer)).toBe(false)
    expect(mayMoveAgent({ is_auto: true }, editor)).toBe(false)
    expect(mayMoveAgent({ is_auto: true }, { canEdit: true, role: 'admin' })).toBe(true)
  })
})

describe('cannotRunIds', () => {
  it('joins the list’s sentence and the models read', () => {
    const ids = cannotRunIds([{ id: 1, unavailable: CREDIT }, { id: 2, unavailable: null }], read([row(3, 'not_callable')]))
    expect([...ids].sort()).toEqual([1, 3])
  })
})

describe('agentStatusOf (D9)', () => {
  it('reads Error for an agent that cannot run, whatever is stored', () => {
    expect(agentStatusOf('active', true)).toEqual({ word: 'Error', tone: 'error' })
  })

  it('reads Active for active and Paused for any other stored status', () => {
    expect(agentStatusOf('active', false).word).toBe('Active')
    expect(['inactive', 'maintenance', 'error', ''].map((s) => agentStatusOf(s, false).word)).toEqual(
      ['Paused', 'Paused', 'Paused', 'Paused'],
    )
  })

  it('says a paused agent is paused because its module is off (PRD-290 D4)', () => {
    expect(agentStatusOf('paused', false)).toEqual({ word: 'Paused: its module is off', tone: 'paused' })
  })
})

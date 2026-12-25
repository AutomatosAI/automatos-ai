/**
 * SDK 1.8.0 (PRD-291 US-205) — sub-entries in the menu:
 *
 * - The host's SDK meets ^1.8.0 (the exact version is sdk-1.9.0.test.ts's, and validator-parity.test.ts and
 *   types-match-runtime.test.ts hold its three places together).
 * - A theme built against an earlier minor (`^1.5.0`, `^1.6.0`, `^1.7.0`) still loads: the loader's engines check
 *   admits it and its manifest passes the host's validator. The refusal of a newer minor moved to sdk-1.9.0.test.ts.
 * - A core nav item's `children` is optional and declared exactly as it runs (`CoreNavChild`: id, label, href, no
 *   match), and `navigation.resolveActiveNavChildId` names the active one through the host's own resolver.
 * - `RosterAgent` no longer declares `priority_level`; `useAgentStats` stays.
 */
import { readFileSync } from 'fs'
import path from 'path'
import { renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { AGENTS_CHILDREN, CORE_MENU, menuWithModule } from '@/lib/menu/__tests__/menu-fixture'
import { resetMenu, showMenu } from '@/lib/menu/store'
import { satisfiesSdkRange } from '@/lib/theme-host/engines'
import { validateManifest } from '@/lib/theme-host/package-manifest'

import type * as Declared from '../../../packages/theme-sdk/index'
import * as Runtime from '../index'
import type * as RuntimeNav from '../navigation'
import type * as RuntimeAgents from '../pages/agents'

/** True only when A and B are assignable both ways. */
type SameShape<A, B> = [A] extends [B] ? ([B] extends [A] ? true : false) : false
/** True when the field may be left out. */
type IsOptional<T, K extends keyof T> = Record<string, never> extends Pick<T, K> ? true : false

/** The new type and field, declared exactly as they run (tsc, CI's baselined gate, holds these lines). */
const DECLARED_AS_IT_RUNS: [
  SameShape<Declared.CoreNavChild, RuntimeNav.CoreNavChild>,
  SameShape<Declared.CoreNavItem, RuntimeNav.CoreNavItem>,
  SameShape<Declared.RosterAgent, RuntimeAgents.RosterAgent>,
] = [true, true, true]

/** `children` may be left out, so a 1.7.0 item is still a valid one; `priority_level` is gone from the roster agent. */
const ADDITIVE_FOR_NAV_AND_DROPPED_FIELD: [
  IsOptional<Declared.CoreNavItem, 'children'>,
  Omit<Declared.CoreNavItem, 'children'> extends Declared.CoreNavItem ? true : false,
  'priority_level' extends keyof Declared.RosterAgent ? false : true,
  'match' extends keyof Declared.CoreNavChild ? false : true,
] = [true, true, true, true]

const EARLIER_MINORS = ['^1.5.0', '^1.6.0', '^1.7.0'] as const
const CORPUS_PATH = path.resolve(__dirname, '../../../../orchestrator/tests/fixtures/themes/cases.json')
const BASE_MANIFEST = (JSON.parse(readFileSync(CORPUS_PATH, 'utf8')) as { manifests: { base: Record<string, unknown> } })
  .manifests.base

function manifestAsking(sdk: string): Record<string, unknown> {
  return { ...BASE_MANIFEST, engines: { automatos: '^1.1.0', sdk }, uses: ['navigation', 'theme'] }
}

afterEach(() => {
  resetMenu()
})

describe('SDK 1.8.0 — the version', () => {
  it('is met on the host, and what it added is declared as it runs', () => {
    expect(satisfiesSdkRange('^1.8.0', Runtime.SDK_VERSION)).toBe(true)
    expect(DECLARED_AS_IT_RUNS).toEqual([true, true, true])
    expect(ADDITIVE_FOR_NAV_AND_DROPPED_FIELD).toEqual([true, true, true, true])
  })
})

describe('SDK 1.8.0 — a theme built against an earlier minor still loads', () => {
  it.each(EARLIER_MINORS)("%s is admitted by the loader's engines check", (range) => {
    expect(satisfiesSdkRange(range, Runtime.SDK_VERSION)).toBe(true)
  })

  it.each([...EARLIER_MINORS, '^1.8.0'])("%s passes the host's manifest validator", (range) => {
    const result = validateManifest(manifestAsking(range))
    expect(result.errors).toEqual([])
    expect(result.manifest).not.toBeNull()
  })
})

describe('SDK 1.8.0 — sub-entries in the core nav', () => {
  it('hands out an item with sub-entries as id, label and href, frozen, and no children key on the others', () => {
    showMenu(menuWithModule(CORE_MENU))
    const { primary, footer } = renderHook(() => Runtime.useCoreNav()).result.current
    const agents = primary.find((item) => item.id === 'agents')
    expect(agents?.children).toEqual(AGENTS_CHILDREN.map(({ id, label, href }) => ({ id, label, href })))
    expect(Object.isFrozen(agents?.children)).toBe(true)
    expect(agents?.children?.every((child) => Object.isFrozen(child) && !('match' in child))).toBe(true)
    const carriers = [...primary, ...footer].filter((item) => 'children' in item).map((item) => item.id)
    expect(carriers).toEqual(['cmd', 'agents', 'kb']) // PRD-292 §4.3: Command Centre's sections too
  })

  it('names the active sub-entry with the host resolver, and nothing before a menu is known', () => {
    expect(Runtime.resolveActiveNavChildId('/agents/org-chart')).toBeNull()
    showMenu(CORE_MENU)
    expect(Runtime.resolveActiveNavChildId('/agents/org-chart')).toBe('agents/org-chart')
    expect(Runtime.resolveActiveNavChildId('/agents/12')).toBe('agents/roster')
    expect(Runtime.resolveActiveNavChildId('/documents/knowledge-graph')).toBe('kb/knowledge-graph')
    expect(Runtime.resolveActiveNavChildId('/tools')).toBeNull()
    expect(Runtime.resolveActiveNavId('/agents/org-chart')).toBe('agents')
  })

  it('keeps useAgentStats for a theme of its own', () => {
    expect(typeof Runtime.useAgentStats).toBe('function')
  })
})

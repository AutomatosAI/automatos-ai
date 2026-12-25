/**
 * SDK 1.9.0 (PRD-320): a workflow's rows in what needs you.
 *
 * - The host's SDK is 1.9.0 (shared-modules.json, the types package and contract.py's twin, held together by
 *   validator-parity.test.ts and types-match-runtime.test.ts).
 * - A theme built against an earlier minor still loads, and one that asks for a newer minor is refused.
 * - A row carries `run_id`, which may be left out, so a 1.8.0 row is still a valid one.
 */
import { readFileSync } from 'fs'
import path from 'path'
import { describe, expect, it } from 'vitest'

import { satisfiesSdkRange } from '@/lib/theme-host/engines'
import { validateManifest } from '@/lib/theme-host/package-manifest'
import sharedModules from '@/lib/theme-host/shared-modules.json'

import type { NeedsYouAskRow, NeedsYouTicketRow } from '../../../packages/theme-sdk/areas/pages-command-center'
import * as Runtime from '../index'

const read = (file: string) => JSON.parse(readFileSync(path.resolve(__dirname, '../../../..', file), 'utf8'))
const BASE = read('orchestrator/tests/fixtures/themes/cases.json').manifests.base as Record<string, unknown>
const asking = (sdk: string) => ({ ...BASE, engines: { automatos: '^1.1.0', sdk }, uses: ['navigation', 'theme'] })

/** The new values and the new field (tsc, CI's baselined gate, holds these lines). */
const ASKED: Pick<NeedsYouAskRow, 'source' | 'run_id'> = { source: 'workflow', run_id: 'run-1' }
const STUCK: Pick<NeedsYouTicketRow, 'why' | 'run_id'> = { why: 'workflow_stuck', run_id: 'run-1' }
const AS_BEFORE: Pick<NeedsYouAskRow, 'source' | 'run_id'> = { source: 'grant' }

describe('SDK 1.9.0', () => {
  it('is 1.9.0 on the host, in its SDK module and in its types package', () => {
    expect([sharedModules.sdkVersion, Runtime.SDK_VERSION, read('frontend/packages/theme-sdk/package.json').version]).toEqual(['1.9.0', '1.9.0', '1.9.0'])
    expect([ASKED.run_id, STUCK.run_id, AS_BEFORE.run_id]).toEqual(['run-1', 'run-1', undefined])
  })

  it.each(['^1.5.0', '^1.7.0', '^1.8.0', '^1.9.0', '1.9.0'])('a theme that asks for %s loads', (range) => {
    expect(satisfiesSdkRange(range, Runtime.SDK_VERSION)).toBe(true)
    expect(validateManifest(asking(range)).errors).toEqual([])
  })

  it('refuses a theme that asks for a newer minor', () => {
    expect(satisfiesSdkRange('^1.10.0', Runtime.SDK_VERSION)).toBe(false)
    expect(validateManifest(asking('^1.10.0')).errors.map((error) => error.code)).toContain('ENGINES_MISMATCH')
  })
})

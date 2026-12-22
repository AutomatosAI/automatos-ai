/**
 * PRD-279 US-303 — the edition's name and the reported version's form. Only a version of the release's or a
 * commit id's form is read from GET /api/system/health's answer. Profile's line beside the edition is tested
 * with the section (components/settings/sections/profile/__tests__/profile-section.test.tsx), About's with About.
 */
import { describe, expect, it } from 'vitest'

import { EDITION_LABELS, reportedVersion } from '../install-version'

describe('the version beside the edition (PRD-279 US-303)', () => {
  it('names each edition', () => {
    expect(EDITION_LABELS).toEqual({ local: 'Local edition', saas: 'Hosted edition', enterprise: 'Enterprise edition' })
  })

  it('reads a release version and a build from main by its commit id', () => {
    expect(reportedVersion({ overall_status: 'healthy', version: '0.12.0-rc.1' })).toBe('0.12.0-rc.1')
    const commit = '0d9f0ac594c3783e62a30e6c5ce75164028850db'
    expect(reportedVersion({ version: commit })).toBe(commit)
  })

  it('reads only a version of the release form or a commit id from the answer', () => {
    expect(reportedVersion({ version: '0.12.0' })).toBe('0.12.0')
    expect(reportedVersion({ version: 'dev' })).toBe('dev')
    for (const answer of [null, undefined, 'x', {}, { version: 12 }, { version: '' },
      { version: '<b>0.12.0</b>' }, { version: '0.12.0\nnext' }, { version: '-rc' }, { version: 'a'.repeat(129) }]) {
      expect(reportedVersion(answer)).toBeNull()
    }
  })
})

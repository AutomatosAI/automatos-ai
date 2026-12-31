/** Links already sent in chat, notices and bookmarks keep the old page's addresses. Each lands where its part is now. */
import { describe, expect, it } from 'vitest'

import { movedPdlcAddress, pdlcAppHref } from '../old-links'

describe('movedPdlcAddress', () => {
  it.each([
    ['?open=connect', '', '/pdlc/connect'],
    ['?tab=targets', '', '/pdlc/targets'],
    ['?tab=clusters', '', '/pdlc/targets'],
    ['?tab=reviews', '', '/pdlc/reviews'],
    ['?tab=compound', '', '/pdlc/compound'],
    ['?tab=learnings', '', '/pdlc/compound'],
    ['?tab=compound&learning=l-1', '', '/pdlc/compound?learning=l-1'],
    ['?tab=targets&connect=cluster', '', '/pdlc/targets?connect=cluster'],
    ['', '#learnings', '/pdlc/compound'],
    ['', '#blueprints-app-1', '/pdlc/apps/app-1#blueprints-app-1'],
    ['?tab=apps', '#blueprints-app-1', '/pdlc/apps/app-1#blueprints-app-1'],
  ])('leads /pdlc%s%s to %s', (search, hash, page) => {
    expect(movedPdlcAddress(search, hash)).toBe(page)
  })

  it.each([
    ['', ''],
    ['?tab=apps', ''],
    ['?tab=constructor', ''],
    ['?tab=__proto__', ''],
    ['?open=other', '#somewhere'],
    ['', '#blueprints-'],
  ])('leaves /pdlc%s%s on the front page', (search, hash) => {
    expect(movedPdlcAddress(search, hash)).toBeNull()
  })

  it('never leads out of the PDLC pages, whatever the app is called', () => {
    expect(movedPdlcAddress('', '#blueprints-..%2F..%2Fsettings')).toMatch(/^\/pdlc\/apps\/\.\.%2F\.\.%2Fsettings#/)
    expect(movedPdlcAddress('', '#blueprints-%')).toMatch(/^\/pdlc\/apps\/%25#/)
    expect(pdlcAppHref('a/b?c')).toBe('/pdlc/apps/a%2Fb%3Fc')
  })
})

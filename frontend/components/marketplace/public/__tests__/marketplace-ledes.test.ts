/**
 * PRD-286 W2 — apps left the Marketplace for Tools & Integrations, so the Marketplace's header
 * lines (the visitor's and the member's) and its share card name what it does list, the same
 * things in the same words, and never tools, apps or applications. PRD-287 D4: models left it for
 * Settings → Models, so the lines no longer name LLMs either.
 */
import { describe, expect, it } from 'vitest'

import { MARKETPLACE_DESCRIPTION } from '@/lib/marketplace/share-card'

import { MARKETPLACE_HOLDS, MEMBER_LEDE, VISITOR_LEDE } from '../copy'

const LISTED = ['Themes', 'agents', 'Playbooks', 'packages', 'plugins', 'skills']
const NOT_LISTED = /\btools?\b|applications?|\bapps?\b|\bLLMs?\b/i

describe('what the Marketplace says it lists', () => {
  it('names themes, agents, Playbooks, packages, plugins and skills', () => {
    LISTED.forEach((thing) => expect(MARKETPLACE_HOLDS).toContain(thing))
  })

  it('says the same in the visitor’s line, the member’s line and the share card', () => {
    expect(VISITOR_LEDE.startsWith(MARKETPLACE_HOLDS)).toBe(true)
    expect(MEMBER_LEDE.startsWith(MARKETPLACE_HOLDS)).toBe(true)
    expect(MARKETPLACE_DESCRIPTION.startsWith(MARKETPLACE_HOLDS)).toBe(true)
  })

  it('promises no tools, apps, applications or LLMs', () => {
    ;[VISITOR_LEDE, MEMBER_LEDE, MARKETPLACE_DESCRIPTION].forEach((text) => expect(text).not.toMatch(NOT_LISTED))
  })
})

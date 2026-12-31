/**
 * Every setup card the server can send is drawn. The server's list of provider pages and the browser's are read
 * side by side, so a manifest added on one side only fails here instead of leaving a chat that asks for a card
 * nobody can see.
 */
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'

import { turnPartsOf } from '@/lib/chat/turn-parts'
import { SETUP_PAGE_URLS } from '@/lib/setup-page-urls'

const SPECS = readFileSync(resolve(__dirname, '../../../../orchestrator/core/credentials/connection_specs.py'), 'utf8')
const SERVER_URLS = [...SPECS.matchAll(/deep_link_url="([^"]+)"/g)].map((match) => match[1])

const card = (deep_link_url: string) => ({
  type: 'setup_connection@1',
  credential_type: 'firebase_service_account',
  display_name: 'Firebase',
  deep_link_url,
  fields: [{ name: 'token', label: 'Token', kind: 'secret' }],
})

describe('the provider pages a setup card links to', () => {
  it('are the same on the server and here', () => {
    expect(SERVER_URLS.length).toBeGreaterThan(0)
    expect([...SETUP_PAGE_URLS].sort()).toEqual([...new Set(SERVER_URLS)].sort())
  })

  it.each(SERVER_URLS)('draws the card for %s', (url) => {
    expect(turnPartsOf([card(url)]).setupConnections?.[0]?.deepLinkUrl).toBe(url)
  })

  it.each([
    'https://console.aws.amazon.com/cloudformation/home?templateURL=https://evil.example/x.yml',
    'https://console.aws.amazon.com/amplify/home#/create',
    'https://console.firebase.google.com.evil.example/',
    'http://console.firebase.google.com/',
  ])('drops a card for %s', (url) => {
    expect(turnPartsOf([card(url)]).setupConnections).toBeUndefined()
  })
})

/**
 * PRD-293 US-209 — `incomingWords` reads a stored channel as the channels read answers it (`ConnectedChannel`):
 * what happens to a message that comes in, in words, or null when the read does not say.
 */
import { describe, expect, it } from 'vitest'

import type { ConnectedChannel } from '@/components/settings/channels/channel-types'

import { incomingWords } from '../channel-facts'

function channel(trigger_mode: string | null | undefined): ConnectedChannel {
  return { trigger_mode } as ConnectedChannel
}

describe('incomingWords', () => {
  it('says what happens to an incoming message for each mode the read answers', () => {
    expect(incomingWords(channel('strict'))).toBe('Held for approval')
    expect(incomingWords(channel('communication_only'))).toBe('Conversation answered; requests held for approval')
    expect(incomingWords(channel('allow_all'))).toBe('All passed on')
  })

  it('is null when the read does not say, or says a mode it does not know', () => {
    expect(incomingWords(channel(null))).toBeNull()
    expect(incomingWords(channel(undefined))).toBeNull()
    expect(incomingWords(channel('something_new'))).toBeNull()
  })
})

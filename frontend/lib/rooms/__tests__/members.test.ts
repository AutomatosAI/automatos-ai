/**
 * PRD-289 Wave 1 (US-108) — members as the pickers use them: a key per member (a person and an agent may share an
 * id), the candidates not yet in the room, the members the `@` list offers, and who is the person signed in.
 */
import { describe, expect, it } from 'vitest'
import { isMe, isMentionable, memberKey, mentionableMembers, notInRoom, parseMemberKey } from '../members'
import type { RoomMember } from '../types'

const MEMBERS: readonly RoomMember[] = [
  { type: 'user', id: 7, name: 'Rita', role: 'owner', addedAt: null },
  { type: 'agent', id: 7, name: 'Auto', role: 'member', addedAt: null },
  { type: 'user', id: 8, name: '  ', role: 'member', addedAt: null },
]

describe('members', () => {
  it('keys a person and an agent with the same id apart, and reads a key back', () => {
    expect(memberKey({ type: 'user', id: 7 })).not.toBe(memberKey({ type: 'agent', id: 7 }))
    expect(parseMemberKey('agent:7')).toEqual({ type: 'agent', id: 7 })
    expect(parseMemberKey('team:7')).toBeNull()
    expect(parseMemberKey('user:0')).toBeNull()
    expect(parseMemberKey('user')).toBeNull()
  })

  it('leaves out candidates already in the room', () => {
    const candidates = [
      { type: 'user' as const, id: 7, name: 'Rita' },
      { type: 'user' as const, id: 9, name: 'Sam' },
      { type: 'agent' as const, id: 7, name: 'Auto' },
      { type: 'agent' as const, id: 9, name: 'Scout' },
    ]
    expect(notInRoom(candidates, MEMBERS).map((row) => row.name)).toEqual(['Sam', 'Scout'])
  })

  it('offers the named members to the @ list', () => {
    expect(mentionableMembers(MEMBERS)).toEqual([
      { type: 'user', id: 7, name: 'Rita' },
      { type: 'agent', id: 7, name: 'Auto' },
    ])
  })

  it('excludes paused, inactive, and non-answering agents from the @ list', () => {
    const mixed: readonly RoomMember[] = [
      { type: 'user', id: 1, name: 'Rita', role: 'owner', addedAt: null },
      { type: 'agent', id: 7, name: 'Auto', role: 'member', addedAt: null, status: 'active', canAnswer: true },
      { type: 'agent', id: 8, name: 'Watchkeeper', role: 'member', addedAt: null, status: 'paused', canAnswer: false },
      { type: 'agent', id: 9, name: 'Retired', role: 'member', addedAt: null, status: 'inactive' },
      { type: 'agent', id: 10, name: 'Terminal Bot', role: 'member', addedAt: null, status: 'active', canAnswer: false },
      { type: 'agent', id: 11, name: 'Legacy Agent', role: 'member', addedAt: null },
    ]
    expect(mentionableMembers(mixed)).toEqual([
      { type: 'user', id: 1, name: 'Rita' },
      { type: 'agent', id: 7, name: 'Auto' },
      { type: 'agent', id: 11, name: 'Legacy Agent' },
    ])
    expect(isMentionable(mixed[0])).toBe(true)
    expect(isMentionable(mixed[1])).toBe(true)
    expect(isMentionable(mixed[2])).toBe(false)
    expect(isMentionable(mixed[3])).toBe(false)
    expect(isMentionable(mixed[4])).toBe(false)
    expect(isMentionable(mixed[5])).toBe(true)
  })

  it('knows the person signed in, never an agent with their id', () => {
    expect(isMe({ type: 'user', id: 7 }, 7)).toBe(true)
    expect(isMe({ type: 'agent', id: 7 }, 7)).toBe(false)
    expect(isMe({ type: 'user', id: 7 }, null)).toBe(false)
  })
})

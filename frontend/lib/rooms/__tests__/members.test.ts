/**
 * PRD-289 Wave 1 (US-108) — members as the pickers use them: a key per member (a person and an agent may share an
 * id), the candidates not yet in the room, the members the `@` list offers, and who is the person signed in.
 */
import { describe, expect, it } from 'vitest'
import { isMe, memberKey, mentionableMembers, notInRoom, parseMemberKey } from '../members'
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

  it('knows the person signed in, never an agent with their id', () => {
    expect(isMe({ type: 'user', id: 7 }, 7)).toBe(true)
    expect(isMe({ type: 'agent', id: 7 }, 7)).toBe(false)
    expect(isMe({ type: 'user', id: 7 }, null)).toBe(false)
  })
})

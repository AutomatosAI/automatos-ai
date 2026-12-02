/**
 * PRD-289 Wave 1 (US-108, §5.2, D8, D10) — what each room role and workspace role is offered, mirroring the backend's
 * role table: making a room is rooms:create (owner, admin, editor); managing any room is rooms:manage (owner, admin);
 * a room's owner manages it whatever their workspace role; an owner or member posts and a room viewer only reads;
 * mentioning an agent needs agents:execute, which a workspace viewer lacks; on the one-person edition (local) adding a
 * person is never offered; an unknown workspace role grants nothing.
 */
import { describe, expect, it } from 'vitest'

import { mayCreateRooms, mayRunAgents, roomAbilities } from '../permissions'

describe('mayCreateRooms and mayRunAgents', () => {
  it('follow the role table', () => {
    expect(['owner', 'admin', 'editor', 'viewer', 'member', null, undefined].map(mayCreateRooms)).toEqual([
      true, true, true, false, false, false, false,
    ])
    expect(['owner', 'admin', 'editor', 'viewer', null].map(mayRunAgents)).toEqual([true, true, true, false, false])
  })
})

describe('roomAbilities', () => {
  it('a room owner manages, posts, mentions agents and adds people on a hosted edition', () => {
    expect(roomAbilities({ workspaceRole: 'editor', myRole: 'owner', onePerson: false })).toEqual({
      canPost: true, canMentionAgents: true, canManage: true, canAddPeople: true, canAddAgents: true, canLeave: true,
    })
  })

  it('a room member posts and leaves, and does not manage', () => {
    expect(roomAbilities({ workspaceRole: 'editor', myRole: 'member', onePerson: false })).toMatchObject({
      canPost: true, canMentionAgents: true, canManage: false, canAddPeople: false, canAddAgents: false, canLeave: true,
    })
  })

  it('a room viewer sees the room and no composer', () => {
    expect(roomAbilities({ workspaceRole: 'editor', myRole: 'viewer', onePerson: false })).toMatchObject({
      canPost: false, canMentionAgents: false, canManage: false, canLeave: true,
    })
  })

  it('a workspace viewer who is a room member posts but is never offered an agent', () => {
    expect(roomAbilities({ workspaceRole: 'viewer', myRole: 'member', onePerson: false })).toMatchObject({
      canPost: true, canMentionAgents: false,
    })
  })

  it('a workspace admin manages a room they are not in, and cannot leave it', () => {
    expect(roomAbilities({ workspaceRole: 'admin', myRole: null, onePerson: false })).toMatchObject({
      canPost: false, canManage: true, canAddPeople: true, canLeave: false,
    })
  })

  it('on the one-person edition, adding a person is never offered; adding an agent is', () => {
    expect(roomAbilities({ workspaceRole: 'owner', myRole: 'owner', onePerson: true })).toMatchObject({
      canManage: true, canAddPeople: false, canAddAgents: true,
    })
  })

  it('an unknown workspace role grants nothing beyond the room role', () => {
    expect(roomAbilities({ workspaceRole: undefined, myRole: 'member', onePerson: false })).toMatchObject({
      canPost: true, canMentionAgents: false, canManage: false,
    })
  })
})

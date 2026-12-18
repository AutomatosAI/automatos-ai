/**
 * PRD-289 Wave 1 (US-108, D4) — the mention model: typing `@` offers the room's members (agents only to someone who may
 * run them, never the person to themselves); picking one inserts `@Name ` and records the member; what is sent is the
 * recorded members whose name is still in the text, in the order they appear; a name typed by hand records nothing.
 */
import { describe, expect, it } from 'vitest'

import {
  EMPTY_DRAFT,
  MAX_MENTIONS_PER_MESSAGE,
  MENTION_LIST_MAX,
  appendMention,
  insertMention,
  mentionCandidates,
  mentionQueryAt,
  mentionsToSend,
  presentMentions,
  type MentionDraft,
} from '../mentions'
import type { RoomCandidate } from '../types'

const ADA: RoomCandidate = { type: 'user', id: 1, name: 'Ada Lovelace' }
const ALAN: RoomCandidate = { type: 'user', id: 2, name: 'Alan' }
const AUTO: RoomCandidate = { type: 'agent', id: 7, name: 'Auto' }
const RESEARCHER: RoomCandidate = { type: 'agent', id: 9, name: 'Researcher' }
const MEMBERS = [ADA, ALAN, AUTO, RESEARCHER]

function typed(text: string): MentionDraft {
  return { ...EMPTY_DRAFT, text }
}

function pick(draft: MentionDraft, member: RoomCandidate): MentionDraft {
  const at = mentionQueryAt(draft.text, draft.text.length)
  if (!at) throw new Error(`no @ query in "${draft.text}"`)
  return insertMention(draft, at, member).draft
}

describe('mentionQueryAt', () => {
  it('finds the @query before the caret, at the start or after a space', () => {
    expect(mentionQueryAt('@', 1)).toEqual({ start: 0, end: 1, query: '' })
    expect(mentionQueryAt('hi @Au', 6)).toEqual({ start: 3, end: 6, query: 'Au' })
    expect(mentionQueryAt('hi\n@re', 6)).toEqual({ start: 3, end: 6, query: 're' })
  })

  it('is null inside a word (an email), after a space, or with no @', () => {
    expect(mentionQueryAt('ada@example', 11)).toBeNull()
    expect(mentionQueryAt('@Auto done', 10)).toBeNull()
    expect(mentionQueryAt('hello', 5)).toBeNull()
  })

  it('reads only what is before the caret', () => {
    expect(mentionQueryAt('@Au and more', 3)).toEqual({ start: 0, end: 3, query: 'Au' })
  })
})

describe('mentionCandidates', () => {
  it('offers people and agents to someone who may run agents, names starting with the query first', () => {
    expect(mentionCandidates(MEMBERS, 'a', { agents: true }).map((m) => m.name)).toEqual([
      'Ada Lovelace', 'Alan', 'Auto', 'Researcher',
    ])
    expect(mentionCandidates(MEMBERS, 'RES', { agents: true })).toEqual([RESEARCHER])
  })

  it('never offers agents to someone who may not run them (a workspace viewer)', () => {
    expect(mentionCandidates(MEMBERS, '', { agents: false })).toEqual([ADA, ALAN])
  })

  it('does not offer the person to themselves', () => {
    expect(mentionCandidates(MEMBERS, '', { agents: true, self: { type: 'user', id: 1 } })).not.toContainEqual(ADA)
  })

  it(`shows at most ${MENTION_LIST_MAX}`, () => {
    const many = Array.from({ length: 20 }, (_, i): RoomCandidate => ({ type: 'user', id: 100 + i, name: `Person ${i}` }))
    expect(mentionCandidates(many, 'person', { agents: true })).toHaveLength(MENTION_LIST_MAX)
  })
})

describe('insertMention', () => {
  it('replaces the @query with @Name and a space, and puts the caret after it', () => {
    const draft = typed('ask @Au please')
    const at = mentionQueryAt(draft.text, 7)
    expect(at).not.toBeNull()
    const inserted = insertMention(draft, at!, AUTO)
    expect(inserted.draft.text).toBe('ask @Auto  please')
    expect(inserted.caret).toBe('ask @Auto '.length)
    expect(inserted.draft.mentions).toEqual([AUTO])
  })

  it('records a member once, however often it is picked', () => {
    const once = pick(typed('@'), AUTO)
    const twice = pick({ ...once, text: `${once.text}and @` }, AUTO)
    expect(twice.text).toBe('@Auto and @Auto ')
    expect(twice.mentions).toEqual([AUTO])
  })
})

describe('what is sent', () => {
  it('sends the picked members, as {type, id}, in the order they appear in the text', () => {
    let draft = pick(typed('@'), RESEARCHER)
    draft = pick({ ...draft, text: `${draft.text}then @` }, ADA)
    draft = { ...draft, text: `@Ada Lovelace first, ${draft.text}` }
    expect(mentionsToSend(draft)).toEqual([
      { type: 'user', id: 1 },
      { type: 'agent', id: 9 },
    ])
  })

  it('drops a mention whose name was edited out of the text', () => {
    const draft = pick(typed('@'), AUTO)
    expect(mentionsToSend(draft)).toEqual([{ type: 'agent', id: 7 }])
    const edited = { ...draft, text: '@Aut ' }
    expect(mentionsToSend(edited)).toEqual([])
    expect(presentMentions(edited)).toEqual([])
  })

  it('sends nothing for a name typed by hand, never picked', () => {
    expect(mentionsToSend(typed('@Auto please look'))).toEqual([])
  })

  it('matches a whole name only: @Autobot is not @Auto', () => {
    const draft = pick(typed('@'), AUTO)
    expect(mentionsToSend({ ...draft, text: '@Autobot hi' })).toEqual([])
    expect(mentionsToSend({ ...draft, text: 'hi @Auto, look' })).toEqual([{ type: 'agent', id: 7 }])
  })

  it('gives a longer name its place: @Alan Turing is not also @Alan', () => {
    const turing: RoomCandidate = { type: 'user', id: 3, name: 'Alan Turing' }
    const draft: MentionDraft = { text: '@Alan Turing hello', mentions: [ALAN, turing] }
    expect(mentionsToSend(draft)).toEqual([{ type: 'user', id: 3 }])
    expect(mentionsToSend({ ...draft, text: '@Alan Turing and @Alan' })).toEqual([
      { type: 'user', id: 3 },
      { type: 'user', id: 2 },
    ])
  })
})

describe('appendMention', () => {
  it('inserts @Name into an empty draft without an open @query', () => {
    const inserted = appendMention(EMPTY_DRAFT, AUTO)
    expect(inserted.draft.text).toBe('@Auto ')
    expect(inserted.caret).toBe('@Auto '.length)
    expect(mentionsToSend(inserted.draft)).toEqual([{ type: 'agent', id: 7 }])
  })

  it('preserves existing draft text and avoids double spaces', () => {
    const fromText = appendMention(typed('please check logs'), AUTO)
    expect(fromText.draft.text).toBe('please check logs @Auto ')
    expect(mentionsToSend(fromText.draft)).toEqual([{ type: 'agent', id: 7 }])

    const second = appendMention(fromText.draft, RESEARCHER)
    expect(second.draft.text).toBe('please check logs @Auto @Researcher ')
    expect(mentionsToSend(second.draft)).toEqual([
      { type: 'agent', id: 7 },
      { type: 'agent', id: 9 },
    ])
  })

  it('does not duplicate an already-mentioned member or a hand-typed @Name', () => {
    const once = appendMention(EMPTY_DRAFT, AUTO)
    const twice = appendMention(once.draft, AUTO)
    expect(twice.draft).toEqual(once.draft)
    expect(twice.caret).toBe(once.draft.text.length)

    const handTyped = appendMention(typed('@Auto pull the last 50 logs'), AUTO)
    expect(handTyped.draft.text).toBe('@Auto pull the last 50 logs')
    expect(mentionsToSend(handTyped.draft)).toEqual([{ type: 'agent', id: 7 }])
  })

  it(`respects the ${MAX_MENTIONS_PER_MESSAGE} mention cap`, () => {
    const members = Array.from({ length: MAX_MENTIONS_PER_MESSAGE + 1 }, (_, i): RoomCandidate => ({
      type: 'agent',
      id: i + 1,
      name: `Agent${i}`,
    }))
    let draft = EMPTY_DRAFT
    for (const member of members) {
      draft = appendMention(draft, member).draft
    }
    expect(mentionsToSend(draft)).toHaveLength(MAX_MENTIONS_PER_MESSAGE)
    expect(draft.text).not.toContain(`@Agent${MAX_MENTIONS_PER_MESSAGE}`)
  })
})

/**
 * SDK 1.7.0 (PRD-289 US-403) — conversations of several people and agents, additive only:
 *
 * - The host's SDK is 1.7.0 (shared-modules.json, the types package and contract.py's twin, held together by
 *   validator-parity.test.ts and types-match-runtime.test.ts).
 * - A theme built against the previous minor (`^1.6.0`) still loads: the loader's engines check admits it, and its
 *   manifest passes the host's validator. One that asks for a newer minor is still refused.
 * - The new chat fields are optional and declared exactly as they run: a message with no `author` is still a valid
 *   HostChatMessage, and a conversation with no `kind` or `members` a valid HostChatConversation.
 * - The chat area reads /api/chat, which never answers a room, so its copies set none of them: a personal chat's
 *   message carries no author (even one a raw message holds), and its conversation no kind or members.
 */
import { readFileSync } from 'fs'
import path from 'path'
import { describe, expect, it, vi } from 'vitest'

import type { ChatConversationView } from '@/lib/chat-controller/view-model'
import sharedModules from '@/lib/theme-host/shared-modules.json'
import { satisfiesSdkRange } from '@/lib/theme-host/engines'
import { validateManifest } from '@/lib/theme-host/package-manifest'
import type { ChatMessage } from '@/types'

import type * as Declared from '../../../packages/theme-sdk/index'
import type * as RuntimeChat from '../chat'
import * as Runtime from '../index'
import { hostConversation, hostMessages, type ControllerReading } from '../internal/chat-view'

/** True only when A and B are assignable both ways. */
type SameShape<A, B> = [A] extends [B] ? ([B] extends [A] ? true : false) : false
/** True when the field may be left out. */
type IsOptional<T, K extends keyof T> = Record<string, never> extends Pick<T, K> ? true : false

/** The new types and fields, declared exactly as they run (tsc, CI's baselined gate, holds these lines). */
const DECLARED_AS_IT_RUNS: [
  SameShape<Declared.HostChatAuthor, RuntimeChat.HostChatAuthor>,
  SameShape<Declared.HostChatMember, RuntimeChat.HostChatMember>,
  SameShape<Declared.HostConversationKind, RuntimeChat.HostConversationKind>,
  SameShape<Pick<Declared.HostChatMessage, 'author'>, Pick<RuntimeChat.HostChatMessage, 'author'>>,
  SameShape<Pick<Declared.HostChatConversation, 'kind' | 'members'>, Pick<RuntimeChat.HostChatConversation, 'kind' | 'members'>>,
] = [true, true, true, true, true]

/** Every new field may be left out: a 1.6.0 message or conversation is still a valid one. */
const ADDITIVE_ONLY: [
  IsOptional<Declared.HostChatMessage, 'author'>,
  IsOptional<Declared.HostChatConversation, 'kind'>,
  IsOptional<Declared.HostChatConversation, 'members'>,
  Omit<Declared.HostChatMessage, 'author'> extends Declared.HostChatMessage ? true : false,
] = [true, true, true, true]

/** A conversation as 1.6.0 handed it out: no kind, no members. */
const CONVERSATION_OF_1_6_0: Declared.HostChatConversation = { key: 'c1', chatId: 'c1', title: null }

const PREVIOUS_MINOR = '^1.6.0'
const CORPUS_PATH = path.resolve(__dirname, '../../../../orchestrator/tests/fixtures/themes/cases.json')
const BASE_MANIFEST = (JSON.parse(readFileSync(CORPUS_PATH, 'utf8')) as { manifests: { base: Record<string, unknown> } })
  .manifests.base

function manifestAsking(sdk: string): Record<string, unknown> {
  return { ...BASE_MANIFEST, engines: { automatos: '^1.1.0', sdk }, uses: ['cards', 'chat'] }
}

function reading(messages: ChatMessage[]): ControllerReading {
  const approvals = { of: () => [], loose: [], answered: vi.fn(), closed: vi.fn(), waiting: false }
  return { messages, streaming: false, isStopped: () => false, deliverablesOf: () => [], approvals } as unknown as ControllerReading
}

const VIEW = { key: 'c1', chatId: 'c1', title: null, messages: [], awaitingReply: false } as unknown as ChatConversationView

describe('SDK 1.7.0 — the version', () => {
  it('is 1.7.0 on the host, in its SDK module and in its types package', () => {
    const typesPackage = JSON.parse(
      readFileSync(path.resolve(__dirname, '../../../packages/theme-sdk/package.json'), 'utf8'),
    ) as { version: string }
    expect(sharedModules.sdkVersion).toBe('1.7.0')
    expect(Runtime.SDK_VERSION).toBe('1.7.0')
    expect(typesPackage.version).toBe('1.7.0')
    expect(DECLARED_AS_IT_RUNS).toEqual([true, true, true, true, true])
    expect(ADDITIVE_ONLY).toEqual([true, true, true, true])
  })
})

describe('SDK 1.7.0 — a theme built against 1.6.0 still loads', () => {
  it('is admitted by the loader’s engines check', () => {
    expect(satisfiesSdkRange(PREVIOUS_MINOR, Runtime.SDK_VERSION)).toBe(true)
    expect(satisfiesSdkRange('^1.7.0', Runtime.SDK_VERSION)).toBe(true)
  })

  it('passes the host’s manifest validator with the chat and cards areas', () => {
    const result = validateManifest(manifestAsking(PREVIOUS_MINOR))
    expect(result.errors).toEqual([])
    expect(result.manifest).not.toBeNull()
  })

  it('still refuses a theme that asks for a newer minor', () => {
    expect(satisfiesSdkRange('^1.8.0', Runtime.SDK_VERSION)).toBe(false)
    const codes = validateManifest(manifestAsking('^1.8.0')).errors.map((error) => error.code)
    expect(codes).toContain('ENGINES_MISMATCH')
  })
})

describe('SDK 1.7.0 — a personal chat sets none of the new fields', () => {
  it('hands out a message with no author, even when the raw message holds one', () => {
    const raw = {
      id: 'm1',
      role: 'user',
      content: 'Hello',
      parts: [{ type: 'text', text: 'Hello' }],
      author: { type: 'user', id: 5, name: 'Rita' },
    } as unknown as ChatMessage

    const [copy] = hostMessages(reading([raw]), VIEW).list

    expect(copy.text).toBe('Hello')
    expect(copy.author).toBeUndefined()
    expect(Object.keys(copy)).not.toContain('author')
  })

  it('hands out a conversation with no kind and no members', () => {
    const conversation = hostConversation(VIEW, vi.fn())

    expect(Object.keys(conversation).sort()).toEqual(Object.keys(CONVERSATION_OF_1_6_0).sort())
    expect(conversation.kind).toBeUndefined()
    expect(conversation.members).toBeUndefined()
  })
})

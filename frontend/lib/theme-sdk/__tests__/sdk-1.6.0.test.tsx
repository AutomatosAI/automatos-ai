/**
 * SDK 1.6.0 — `cards.ReplyExtras`: every card in every theme. A theme's chat page, written against '@automatos/theme-sdk'
 * alone, places ReplyExtras once under each message, over the host's REAL chat controller, conversation loading and
 * session store; the stream hook (useChatWithReceipts) is a stand-in, as chat-controller-cards-cases.test.tsx stands it
 * in, and the cards' own data hooks are stubbed at the hook, as their Studio tests stub them.
 *
 * - A reply that asked the person to connect an app draws the host's connect card, live (the `connectApps` the stream
 *   set) and reloaded (its saved `connect_app@1` part); a `follow_up@1` part draws its line, a `calibration@1` part its
 *   card, in Studio's order: brief and suggestions, connect cards, calibration, follow-up lines, chips.
 * - PRD-287 D12: a reply that asked for a key draws the host's key card (its saved `model_key@1` part) right after the
 *   connect cards, with no release of the theme. Who may add a key and the providers block are stubbed at their hooks.
 * - PRD-300: a reply that drew a dashboard tile draws the host's card (its saved `dashboard_card@1` part) right after
 *   the key cards, with the theme's class. This page's workspace has dashboards off, so the card is its one-line notice
 *   and nothing is asked of the server (the card itself is tested in components/dashboards/chat-card).
 * - `skip` leaves each named kind out; a name the host doesn't know changes nothing; a `skip` that is no list throws.
 * - Chips draw only with `onReply`, and a tap hands it the chip's text; a false answer gives the chips back. Something's
 *   off goes through `onReply` too.
 * - A message the SDK did not hand out (a hand-made object, a copy of a real one) draws nothing; so does a person's
 *   message, and a reply with nothing to draw renders nothing at all.
 * - Each group carries the theme's `className`, never Studio's avatar offset, while Studio's own pieces keep theirs.
 * - `replyWordsAreInExtras` is true exactly when Studio draws the reply without its text part (the brief or the
 *   calibration card holds the words), less a kind the theme skips, and false for a message the SDK did not hand out.
 */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ChatMessage } from '@/types'

const chat = vi.hoisted(() => ({
  options: null as null | Record<string, any>,
  messages: null as null | unknown[],
}))
const api = vi.hoisted(() => ({ getChat: vi.fn(), getChatMessages: vi.fn(), getChatHistory: vi.fn(), putChatSession: vi.fn() }))
const hooks = vi.hoisted(() => ({
  suggestions: [] as unknown[],
  followUps: [] as unknown[],
  followUpsAsked: vi.fn(),
  connections: [] as Array<{ app_name: string; status: string }>,
}))
const reply = vi.hoisted(() => vi.fn())

vi.mock('@/lib/theme-host/api', async (actual) => ({ ...(await actual<object>()), useStepUp: <T,>(action: T): T => action }))
vi.mock('next/navigation', () => ({
  usePathname: () => '/chat',
  useSearchParams: () => new URLSearchParams(''),
  useRouter: () => ({ replace: vi.fn(), push: vi.fn() }),
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), info: vi.fn() } }))
vi.mock('@/lib/chat/api', () => api)
vi.mock('@/lib/page-context', () => ({ usePageContext: () => ({ page: 'chat', route: '/chat' }) }))
vi.mock('@/lib/auth-hooks', () => ({
  useAuth: () => ({ isLoaded: true, isSignedIn: true, getToken: async () => null }),
  useUser: () => ({ isLoaded: true, isSignedIn: true, user: { id: 'u1' } }),
  useSession: () => ({ isLoaded: true, isSignedIn: true, session: null }),
  useOrganization: () => ({ isLoaded: true, organization: null, membership: null }),
  useClerk: () => ({ signOut: async () => undefined }),
}))
// An owner, who may connect apps (components/tools/use-tools-connect.ts); the chat session reads no workspace.
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { role: 'owner' }, isLoading: false }),
  useWorkspaceOptional: () => null,
}))
vi.mock('@/hooks/use-agent-api', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/hooks/use-agent-api')>()),
  useAgents: () => ({ data: [] }),
}))
vi.mock('@/lib/chat/use-chat-with-receipts', () => ({
  useChatWithReceipts: (options: Record<string, any>) => {
    chat.options = options
    return {
      messages: chat.messages ?? options.initialMessages,
      setMessages: vi.fn(),
      sendMessage: vi.fn(),
      reload: vi.fn(),
      stop: vi.fn(),
      status: 'idle',
      isLoading: false,
      awaitingReply: false,
      usage: undefined,
      errorCode: null,
    }
  },
}))
// The cards' own data, at the hook, as their Studio tests stub it.
vi.mock('@/hooks/use-suggestions', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/hooks/use-suggestions')>()),
  useSuggestions: () => ({ data: hooks.suggestions }),
  useStartSuggestion: () => ({ mutate: vi.fn(), reset: vi.fn(), isLoading: false, isError: false, error: null }),
  useHideSuggestion: () => ({ mutate: vi.fn(), reset: vi.fn(), isLoading: false, isError: false, error: null }),
}))
vi.mock('@/hooks/use-digest-api', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/hooks/use-digest-api')>()),
  useSubmitDigestFeedback: () => ({ mutate: vi.fn() }),
  useDigestRating: () => ({ data: undefined }),
}))
vi.mock('@/hooks/use-composio-api', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/hooks/use-composio-api')>()),
  useInitiateConnection: () => ({ mutateAsync: vi.fn() }),
  useConnectedApps: () => ({ data: hooks.connections, isError: false, refetch: async () => ({ data: hooks.connections }) }),
}))
vi.mock('@/hooks/use-tools-api', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/hooks/use-tools-api')>()),
  useWorkspaceApps: () => ({ data: { apps: [], total: 0, needs_connecting: [] } }),
}))
vi.mock('@/hooks/use-follow-ups', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/hooks/use-follow-ups')>()),
  useFollowUps: (chatId: string) => {
    hooks.followUpsAsked(chatId)
    return { data: hooks.followUps }
  },
  useCancelFollowUp: () => ({ mutate: vi.fn(), isLoading: false, error: null }),
}))
vi.mock('@/hooks/use-calibration', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/hooks/use-calibration')>()),
  useCalibrationView: () => ({ data: undefined }),
  useAnswerCalibration: () => ({ available: false, isLoading: false, mutate: vi.fn() }),
}))

// PRD-287 D12: the key card's reads, at the hook: an owner, on an install that lets a workspace add keys.
vi.mock('@/components/models/use-key-permission', () => ({ useKeyPermission: () => 'yes' }))
vi.mock('@/components/settings/models/use-models-summary', () => ({
  useModelsSummary: () => ({ answer: null, loading: false, failed: false, retry: vi.fn() }),
}))
vi.mock('@/hooks/use-provider-registry', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/hooks/use-provider-registry')>()
  return { ...actual, useProviderRegistry: () => actual.STATIC_PROVIDER_FALLBACK }
})

import * as sdk from '@automatos/theme-sdk'
import { SOMETHING_OFF } from '@/components/proactive/calibration-card'
import { FollowUpLines } from '@/components/proactive/follow-up-line'
import { ThreadCalibration } from '@/components/proactive/thread-calibration'
import { BriefAndSuggestionCards } from '@/components/proactive/thread-cards'
import { ThreadConnectApps } from '@/components/proactive/thread-connect-apps'
import { useChatApprovalsStore } from '@/lib/chat-controller/approvals'
import { threadPartsOf } from '@/lib/proactive/thread-parts'
import { satisfiesSdkRange } from '@/lib/theme-host/engines'
import { BOARD_PART } from '@/lib/dashboards/__tests__/card-fixtures'
import { CHAT_CARD_NOTICE } from '@/lib/dashboards/labels-chat-card'

import * as cardsArea from '../cards'
import { forgetPage, message, on, renderPage, seen, serve, setSession, shownChat } from './support/hello-chat-page'
import { inspectableClient } from './support/query-cache'

const CHAT = '5b7f2c1e-8d4a-4f6b-9c3e-1a2b3c4d5e6f'
const OPEN_ID = '7d1c0a52-3e0b-4c55-9a1e-2f6f0c1d9b10'
const CAL_ID = '3f2a1b0c-9d8e-4f7a-b6c5-d4e3f2a1b0c9'
const AT = '2026-12-02T15:10:00+00:00'
const TITLE = 'Look at the Lisbon flights'
const GREETING = 'Morning, Sam.'
const THEME_CLASS = 'theme-reply-cards'
/** Studio's own wrappers: the avatar's width and gap, so a card lines up with the message's bubble. */
const STUDIO_CARDS_CLASS = 'max-w-[92%] space-y-2 pl-11'
const STUDIO_LINES_CLASS = 'max-w-[92%] space-y-1 pl-11'
const CHIPS = ['Yes, go ahead', 'Not now']
const KINDS: readonly sdk.ReplyExtraKind[] = ['brief', 'suggestion', 'connect_app', 'calibration', 'follow_up', 'reply_chips']

const GMAIL = { appName: 'GMAIL', displayName: 'Gmail' }
const GMAIL_PART = { type: 'connect_app@1', app_name: 'GMAIL', display_name: 'Gmail' }
const FOLLOW_UP_PART = { type: 'follow_up@1', follow_up_id: 7, at: AT }
const CHIPS_PART = { type: 'reply_chips@1', replies: CHIPS }
const CALIBRATION = {
  v: 1, id: CAL_ID, empty: false, offers: ['Draft the newsletter', 'Plan the spring hire', 'Price the new menu'],
  lines: [{ id: 'line-1', text: 'You run a bakery in Lisbon.', sources: [{ type: 'deliverable', id: 'd1', label: 'Menu' }] }],
}
const CALIBRATION_PART = { type: 'calibration@1', calibration: CALIBRATION }
const BRIEF_PART = {
  type: 'brief@1',
  brief: {
    v: 1, date: '2026-12-02', greeting: GREETING, prose: 'Two things moved overnight.', spoken: GREETING,
    sections: { needs_you: [], suggestions: [], today: [], since: [], unchecked: [] },
    counts: { needs_you: 0, suggestions: 0, today: 0, since: 0 },
    labels: { sections: {}, more: {}, empty: 'Nothing needs you today.' },
    state_hash: 'hash-7', generated_at: '2026-12-02T06:00:00Z',
  },
}
const SUGGESTION_PART = { type: 'suggestion@1', suggestion_id: OPEN_ID }
const SUGGESTION = {
  id: OPEN_ID, workspace_id: 'ws-1', user_id: 1, source_type: 'check_in', source_agent_id: 4, run_id: null, title: TITLE,
  detail: 'Three runs failed since Monday.', evidence: [], proposed_action: { kind: 'board_task', payload: {} },
  subject_key: 'ticket:0419', severity: 'today', status: 'open', occurrences: 1, last_seen_at: null, started_ref: null,
  decided_via: null, hide_reason: null, decided_at: null, est_credits: null, created_at: null, delivered_at: null,
  expires_at: null,
}
const PENDING_FOLLOW_UP = { id: 7, at: AT, reason: 'See whether the flights moved.', status: 'pending', chat_id: CHAT }

const QUESTION = message('q1', 'user', 'Send the letter to Maya?')
const TEXT = { type: 'text', text: 'I need Gmail to send that. Connect it and I will carry on.' }

/** Auto's reply `id`, its saved parts after its words. */
const autoReply = (parts: readonly unknown[], id = 'm2') => message(id, 'assistant', TEXT.text, { parts: [TEXT, ...parts] })
/** A reply carrying one of every kind ReplyExtras draws. */
const everything = () => autoReply([BRIEF_PART, SUGGESTION_PART, GMAIL_PART, CALIBRATION_PART, FOLLOW_UP_PART, CHIPS_PART])

/** How the theme's page places ReplyExtras in a test: what it skips, whether it replies, and its class. */
const page = { skip: undefined as unknown, replies: false, className: THEME_CLASS as string | undefined }

/** A theme's chat, from the SDK alone: ReplyExtras once under each message, `onReply` on the newest only. */
function ThemeConversation({ conversation }: { readonly conversation: sdk.HostChatConversation }) {
  const themed = sdk.useChatController(conversation)
  seen.chat = themed
  const newest = themed.messages[themed.messages.length - 1]
  return (
    <ol aria-label="Conversation">
      {themed.messages.map((shown) => (
        <li key={shown.id}>
          <p>{shown.text}</p>
          <div data-testid={`extras-${shown.id}`}>
            <sdk.ReplyExtras
              message={shown}
              skip={page.skip as readonly sdk.ReplyExtraKind[] | undefined}
              onReply={page.replies && shown === newest ? reply : undefined}
              className={page.className}
            />
          </div>
        </li>
      ))}
    </ol>
  )
}

function ThemeChatPage() {
  const { conversation } = sdk.useChatController()
  return conversation ? <ThemeConversation key={conversation.key} conversation={conversation} /> : null
}

/** The theme's page on conversation CHAT, stored as `stored`; the stream shows `live` instead when given. */
async function renderChat(stored: ChatMessage[], live?: ChatMessage[]) {
  chat.messages = live ?? null
  setSession(on(CHAT))
  serve(CHAT, 'Send the letter', stored)
  renderPage(<ThemeChatPage />)
  await shownChat(CHAT)
  const last = (live ?? stored)[(live ?? stored).length - 1]
  await waitFor(() => expect(screen.getByTestId(`extras-${last.id}`)).toBeInTheDocument())
}

const extrasOf = (id: string) => screen.getByTestId(`extras-${id}`)

/** Each group ReplyExtras drew under the reply, in order, by what it is. */
function groupsOf(extras: HTMLElement): string[] {
  return Array.from(extras.children, (group) => group.getAttribute('data-testid') ?? (group.hasAttribute('data-reply-chips') ? 'chips' : '?'))
}

/** Whether each kind shows under the reply. */
function kindsShown(extras: HTMLElement): Record<sdk.ReplyExtraKind, boolean> {
  const inside = within(extras)
  return {
    brief: inside.queryAllByLabelText(GREETING).length > 0,
    suggestion: inside.queryAllByRole('article', { name: `Auto suggests: ${TITLE}` }).length > 0,
    connect_app: inside.queryAllByTestId('connect-app-card').length > 0,
    calibration: inside.queryAllByTestId('thread-calibration').length > 0,
    follow_up: inside.queryAllByTestId('follow-up-line').length > 0,
    reply_chips: inside.queryAllByRole('group', { name: 'Replies' }).length > 0,
  }
}

const ALL_SHOWN: Record<sdk.ReplyExtraKind, boolean> = {
  brief: true, suggestion: true, connect_app: true, calibration: true, follow_up: true, reply_chips: true,
}

beforeEach(() => {
  Object.values(api).forEach((fn) => {
    fn.mockReset()
  })
  api.getChatHistory.mockResolvedValue([])
  reply.mockReset()
  hooks.followUpsAsked.mockReset()
  hooks.suggestions = [SUGGESTION]
  hooks.followUps = [PENDING_FOLLOW_UP]
  hooks.connections = []
  useChatApprovalsStore.setState({ filed: [] })
  Object.assign(page, { skip: undefined, replies: false, className: THEME_CLASS })
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  window.localStorage.clear()
  Object.assign(chat, { options: null, messages: null })
  forgetPage()
})

describe('SDK 1.6.0 — the cards area', () => {
  it('exports ReplyExtras and replyWordsAreInExtras through the SDK, on a host that meets ^1.6.0', () => {
    expect(sdk.ReplyExtras).toBe(cardsArea.ReplyExtras)
    expect(sdk.replyWordsAreInExtras).toBe(cardsArea.replyWordsAreInExtras)
    expect(satisfiesSdkRange('^1.6.0', sdk.SDK_VERSION)).toBe(true)
  })
})

describe('SDK 1.6.0 — ReplyExtras draws what the reply carries', () => {
  it('draws the connect card for a live reply: the connectApps the stream set, before anything is saved', async () => {
    const live = message('m2', 'assistant', TEXT.text, { connectApps: [GMAIL] })
    await renderChat([QUESTION, message('m2', 'assistant', '')], [QUESTION, live])
    const card = within(extrasOf('m2')).getByTestId('connect-app-card')
    expect(card).toHaveAttribute('data-app', 'GMAIL')
    expect(within(card).getByTestId('connect-app-button')).toHaveTextContent('Connect Gmail')
  })

  it('draws the connect card for a reloaded reply, from its saved connect_app@1 part', async () => {
    await renderChat([QUESTION, autoReply([GMAIL_PART])])
    expect(within(extrasOf('m2')).getByTestId('connect-app-card')).toHaveAttribute('data-app', 'GMAIL')
  })

  it('draws the key card for a reloaded reply, from its saved model_key@1 part, after the connect cards', async () => {
    const keyPart = { type: 'model_key@1', provider: 'openai', label: 'OpenAI', needs_address: false, reason: 'So Writer can run.' }
    await renderChat([QUESTION, autoReply([GMAIL_PART, keyPart])])
    const extras = extrasOf('m2')
    const card = within(extras).getByTestId('model-key-card')
    expect(card).toHaveAttribute('data-provider', 'openai')
    expect(within(card).getByTestId('model-key-key-input')).toHaveAttribute('type', 'password')
    expect(groupsOf(extras)).toEqual(['thread-connect-apps', 'thread-model-keys'])
    expect(within(extras).getByTestId('thread-model-keys')).toHaveClass(THEME_CLASS)
  })

  it('draws the dashboard tile for a reloaded reply, from its saved dashboard_card@1 part, after the key cards', async () => {
    const keyPart = { type: 'model_key@1', provider: 'openai', label: 'OpenAI', needs_address: false, reason: null }
    await renderChat([QUESTION, autoReply([GMAIL_PART, keyPart, BOARD_PART])])
    const extras = extrasOf('m2')
    expect(groupsOf(extras)).toEqual(['thread-connect-apps', 'thread-model-keys', 'thread-dashboard-card'])
    const card = within(extras).getByTestId('thread-dashboard-card')
    expect(card).toHaveClass(THEME_CLASS)
    expect(card.className).not.toMatch(/pl-11|max-w-\[92%\]/)
    expect(within(card).getByTestId('dashboard-card-notice')).toHaveTextContent(CHAT_CARD_NOTICE)
  })

  it("draws a follow_up@1 part's line, from the caller's own list for the reply's chat", async () => {
    await renderChat([QUESTION, autoReply([FOLLOW_UP_PART])])
    const line = within(extrasOf('m2')).getByTestId('follow-up-line')
    expect(line).toHaveAttribute('data-follow-up-status', 'pending')
    expect(hooks.followUpsAsked).toHaveBeenCalledWith(CHAT)
  })

  it("draws nothing for a follow-up the caller's list does not hold", async () => {
    hooks.followUps = []
    await renderChat([QUESTION, autoReply([FOLLOW_UP_PART])])
    expect(within(extrasOf('m2')).queryByTestId('follow-up-line')).toBeNull()
  })

  it("draws a calibration@1 part's card; Something's off goes through onReply, and is disabled without it", async () => {
    page.replies = true
    await renderChat([QUESTION, autoReply([CALIBRATION_PART])])
    const card = within(extrasOf('m2')).getByTestId('thread-calibration')
    fireEvent.click(within(card).getByRole('button', { name: SOMETHING_OFF }))
    expect(reply).toHaveBeenCalledWith(SOMETHING_OFF)
    cleanup()
    forgetPage()
    page.replies = false
    await renderChat([QUESTION, autoReply([CALIBRATION_PART])])
    expect(within(extrasOf('m2')).getByRole('button', { name: SOMETHING_OFF })).toBeDisabled()
  })

  it("draws every kind in Studio's order: brief and suggestions, connect cards, calibration, follow-up lines, chips", async () => {
    page.replies = true
    await renderChat([QUESTION, everything()])
    const extras = extrasOf('m2')
    expect(groupsOf(extras)).toEqual(['thread-cards', 'thread-connect-apps', 'thread-calibration', 'follow-up-lines', 'chips'])
    expect(kindsShown(extras)).toEqual(ALL_SHOWN)
  })

  it('draws a suggestion only while it is open', async () => {
    hooks.suggestions = []
    await renderChat([QUESTION, autoReply([SUGGESTION_PART])])
    expect(kindsShown(extrasOf('m2')).suggestion).toBe(false)
  })
})

describe('SDK 1.6.0 — skip', () => {
  it.each(KINDS.map((kind) => [kind]))('leaves %s out, and draws the rest', async (kind) => {
    page.replies = true
    page.skip = [kind]
    await renderChat([QUESTION, everything()])
    expect(kindsShown(extrasOf('m2'))).toEqual({ ...ALL_SHOWN, [kind]: false })
  })

  it('ignores a name it does not know', async () => {
    page.replies = true
    page.skip = ['voice_note', 'Connect_App']
    await renderChat([QUESTION, everything()])
    expect(kindsShown(extrasOf('m2'))).toEqual(ALL_SHOWN)
  })

  it('renders nothing at all with every kind skipped', async () => {
    page.replies = true
    page.skip = KINDS
    await renderChat([QUESTION, everything()])
    expect(extrasOf('m2').innerHTML).toBe('')
  })

  it('throws, naming the card and the prop, for a skip that is not a list or an onReply that is not a function', () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const wrapper = inspectableClient().wrapper
    const bad = 'connect_app' as unknown as sdk.ReplyExtraKind[]
    const forged = { id: 'm2', role: 'assistant' } as unknown as sdk.HostChatMessage
    expect(() => render(<sdk.ReplyExtras message={forged} skip={bad} />, { wrapper })).toThrow(
      /^Automatos theme SDK: ReplyExtras needs skip to be a list/,
    )
    expect(() => render(<sdk.ReplyExtras message={forged} onReply={'send' as never} />, { wrapper })).toThrow(
      /ReplyExtras needs onReply to be a function/,
    )
  })
})

describe('SDK 1.6.0 — the chips', () => {
  it('draws none without onReply', async () => {
    await renderChat([QUESTION, autoReply([CHIPS_PART])])
    expect(within(extrasOf('m2')).queryByRole('group', { name: 'Replies' })).toBeNull()
    expect(extrasOf('m2').innerHTML).toBe('')
  })

  it("draws them with onReply on the newest message only; a tap hands onReply the chip's text", async () => {
    page.replies = true
    await renderChat([QUESTION, autoReply([CHIPS_PART], 'm2'), message('q3', 'user', 'Hold on'), autoReply([CHIPS_PART], 'm4')])
    expect(within(extrasOf('m2')).queryByRole('group', { name: 'Replies' })).toBeNull()
    const chip = within(extrasOf('m4')).getByRole('button', { name: `Reply: ${CHIPS[0]}` })
    await act(async () => {
      fireEvent.click(chip)
    })
    expect(reply).toHaveBeenCalledTimes(1)
    expect(reply).toHaveBeenCalledWith(CHIPS[0])
    // Sent: the chips are held until a newer message takes them away, as in Studio.
    expect(chip).toBeDisabled()
  })

  it('gives the chips back when onReply answers false (nothing was sent)', async () => {
    vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    reply.mockReturnValue(false)
    page.replies = true
    await renderChat([QUESTION, autoReply([CHIPS_PART])])
    const chip = within(extrasOf('m2')).getByRole('button', { name: `Reply: ${CHIPS[1]}` })
    await act(async () => {
      fireEvent.click(chip)
    })
    await waitFor(() => expect(chip).toBeEnabled())
    expect(reply).toHaveBeenCalledWith(CHIPS[1])
  })
})

describe('SDK 1.6.0 — only a message the chat area handed out', () => {
  it('draws nothing for a hand-made message, a copy of a real one, or a value of another kind', async () => {
    page.replies = true
    await renderChat([QUESTION, autoReply([GMAIL_PART, CHIPS_PART])])
    const real = seen.chat?.messages[1] as sdk.HostChatMessage
    expect(within(extrasOf('m2')).getByTestId('connect-app-card')).toBeInTheDocument()
    const handMade = { ...real, knownParts: [], text: 'Connect Gmail' }
    const forgeries: unknown[] = [handMade, { ...real }, Object.freeze({ ...real }), null, 'm2', 42]
    for (const forged of forgeries) {
      const { container, unmount } = render(
        <sdk.ReplyExtras message={forged as sdk.HostChatMessage} onReply={reply} />,
        { wrapper: inspectableClient().wrapper },
      )
      expect(container.innerHTML).toBe('')
      unmount()
    }
  })

  it("draws nothing under a person's message, even one carrying a connect part", async () => {
    const asked = message('q1', 'user', 'Connect Gmail?', { parts: [{ type: 'text', text: 'Connect Gmail?' }, GMAIL_PART] })
    page.replies = true
    await renderChat([asked, autoReply([], 'm2')])
    expect(extrasOf('q1').innerHTML).toBe('')
    expect(screen.queryByTestId('connect-app-card')).toBeNull()
  })

  it('renders nothing at all for a reply with nothing to draw', async () => {
    page.replies = true
    await renderChat([QUESTION, autoReply([])])
    expect(extrasOf('m2').innerHTML).toBe('')
  })
})

describe("SDK 1.6.0 — the theme's width, not Studio's alignment", () => {
  it("puts the theme's className on each group, never the avatar's offset; Studio's own pieces keep theirs", async () => {
    page.replies = true
    await renderChat([QUESTION, everything()])
    for (const group of Array.from(extrasOf('m2').children)) {
      expect(group.className).toContain(THEME_CLASS)
      expect(group.className).not.toMatch(/pl-11|max-w-\[92%\]/)
    }
    cleanup()
    const { container } = render(
      <>
        <BriefAndSuggestionCards brief={null} suggestionIds={[OPEN_ID]} />
        <ThreadConnectApps apps={[GMAIL]} />
        <ThreadCalibration chatId={CHAT} calibration={CALIBRATION as never} />
        <FollowUpLines chatId={CHAT} followUps={[{ followUpId: 7, at: AT }]} />
      </>,
      { wrapper: inspectableClient().wrapper },
    )
    expect(Array.from(container.children, (group) => group.className)).toEqual([
      STUDIO_CARDS_CLASS, STUDIO_CARDS_CLASS, STUDIO_CARDS_CLASS, STUDIO_LINES_CLASS,
    ])
  })
})

describe('SDK 1.6.0 — replyWordsAreInExtras: the words show once', () => {
  const BROKEN_BRIEF = { type: 'brief@1', brief: { v: 2 } }
  /** One of each: a brief, a calibration, both, a plain reply, a suggestion, a brief that isn't a Brief@1, connect. */
  const replies = () => [
    QUESTION,
    autoReply([BRIEF_PART], 'm2'),
    autoReply([CALIBRATION_PART], 'm3'),
    autoReply([BRIEF_PART, CALIBRATION_PART], 'm4'),
    autoReply([], 'm5'),
    autoReply([SUGGESTION_PART], 'm6'),
    autoReply([BROKEN_BRIEF], 'm7'),
    autoReply([GMAIL_PART, FOLLOW_UP_PART, CHIPS_PART], 'm8'),
  ]

  /** The theme's copy of message `id`. */
  const shownMessage = (id: string) => seen.chat?.messages.find((shown) => shown.id === id) as sdk.HostChatMessage

  it('is true for a brief reply and a calibration reply, false for an ordinary one', async () => {
    await renderChat(replies())
    expect(['m2', 'm3', 'm4', 'm5', 'm6', 'm7', 'm8'].map((id) => sdk.replyWordsAreInExtras(shownMessage(id)))).toEqual([
      true, true, true, false, false, false, false,
    ])
    expect(sdk.replyWordsAreInExtras(shownMessage('q1'))).toBe(false)
  })

  it('does not count a kind the theme skips', async () => {
    await renderChat(replies())
    expect(sdk.replyWordsAreInExtras(shownMessage('m2'), ['brief'])).toBe(false)
    expect(sdk.replyWordsAreInExtras(shownMessage('m3'), ['calibration'])).toBe(false)
    expect(sdk.replyWordsAreInExtras(shownMessage('m4'), ['brief'])).toBe(true)
    expect(sdk.replyWordsAreInExtras(shownMessage('m4'), ['brief', 'calibration'])).toBe(false)
    expect(sdk.replyWordsAreInExtras(shownMessage('m2'), ['connect_app', 'reply_chips'])).toBe(true)
    expect(sdk.replyWordsAreInExtras(shownMessage('m2'), ['made_up' as sdk.ReplyExtraKind])).toBe(true)
  })

  it("agrees with Studio: true exactly when threadPartsOf takes the reply's text part out", async () => {
    const stored = replies()
    await renderChat(stored)
    const hasText = (core: ChatMessage) => (core.parts ?? []).some((part) => (part as { type?: unknown }).type === 'text')
    for (const core of stored) {
      expect(hasText(core)).toBe(true)
      const studioDropsText = !hasText(threadPartsOf(core).message)
      expect(sdk.replyWordsAreInExtras(shownMessage(core.id)), core.id).toBe(studioDropsText)
    }
  })

  it('is false for a message the SDK did not hand out, and throws for a skip that is not a list', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    await renderChat(replies())
    const real = shownMessage('m2')
    expect(sdk.replyWordsAreInExtras(real)).toBe(true)
    const forgeries: unknown[] = [{ ...real }, Object.freeze({ ...real }), null, 'm2']
    for (const forged of forgeries) {
      expect(sdk.replyWordsAreInExtras(forged as sdk.HostChatMessage)).toBe(false)
    }
    expect(() => sdk.replyWordsAreInExtras(real, 'brief' as never)).toThrow(
      /^Automatos theme SDK: replyWordsAreInExtras needs skip to be a list/,
    )
  })
})

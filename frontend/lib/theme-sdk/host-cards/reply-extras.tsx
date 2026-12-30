/**
 * Theme SDK 1.6.0 — `cards.ReplyExtras`: the host's own cards under one of Auto's replies, placed once under each reply
 * by a theme that draws its own chat page.
 *
 * It draws what Studio draws under the reply (components/chatbot/message-with-receipts.tsx through
 * components/proactive/thread-cards.tsx), with the same components, the same readers and the same rules, in the same
 * order: the day's brief and the suggestions (each only while it is open and not pinned above a composer), the inline
 * "Connect <App>" cards, the calibration card, the follow-up lines (each only while the caller's own list holds it),
 * then the reply chips. A card core adds to that list later appears in every theme that places ReplyExtras, with no
 * release of the theme: PRD-287 D12's key cards (one for each provider the reply asked a key for, after the connect
 * cards) are the first; PRD-300's dashboard tile (the one tile Auto drew, after the key cards, with its figures and "Add
 * to a dashboard"; the reply's time says when its figures are read) is the second; PRD-306's interview card is the third:
 * its answers go through `onReply`, so without it only an answered one draws; PRD-320's workflow card, before the
 * interview, is the fourth. No
 * `ReplyExtraKind` names any of them yet, so a theme cannot skip them.
 *
 * It reads the real message, never the theme's copy: the core message the SDK kept beside the copy it handed out
 * (internal/reply-source.ts). A message the SDK did not hand out, or a person's message, draws nothing.
 *
 * - `skip` leaves out the kinds the theme draws itself (a name it doesn't know is ignored).
 * - The chips draw only with `onReply`, which a theme gives on the conversation's newest message: Studio's chips know
 *   which message is newest from Studio's own message list (newest-message.ts), which a theme's page never fills. A
 *   tap hands the chip's text to `onReply` once; a false answer (nothing was sent) gives the chips back. The
 *   calibration card's Something's off goes through `onReply` too, and is disabled without it.
 * - Studio lines each piece up with the message's bubble (the avatar's offset); here each piece takes the width the
 *   theme gives it, with plain spacing and the theme's `className` on its wrapper.
 * - With nothing to draw (every kind skipped, or the reply carries none) it renders nothing at all.
 *
 * The brief card and the calibration card hold the reply's own words, so Studio draws the reply without its text part
 * when it carries either (lib/proactive/thread-parts.ts). A theme asks `replyWordsAreInExtras(message, skip)` before
 * drawing `message.text` under ReplyExtras, so the words never show twice.
 */
import { useMemo, type ReactElement } from 'react'

import { FollowUpLines } from '@/components/proactive/follow-up-line'
import { ReplyChips as HostReplyChips } from '@/components/proactive/reply-chips'
import { ThreadBlueprintApproval } from '@/components/proactive/thread-blueprint-approval'
import { ThreadCalibration } from '@/components/proactive/thread-calibration'
import { ThreadChangeTimeline } from '@/components/proactive/thread-change-timeline'
import { BriefAndSuggestionCards } from '@/components/proactive/thread-cards'
import { ThreadConnectApps } from '@/components/proactive/thread-connect-apps'
import { ThreadDashboardCard } from '@/components/proactive/thread-dashboard-card'
import { ThreadGrillMe } from '@/components/proactive/thread-grill-me'
import { ThreadModelKeys } from '@/components/proactive/thread-model-keys'
import { ThreadSetupConnections } from '@/components/proactive/thread-setup-connections'
import { ThreadWorkflow } from '@/components/proactive/thread-workflow'
import {
  blueprintApprovalOfMessage,
  changeTimelineOfMessage,
  connectAppsOfMessage,
  dashboardCardOfMessage,
  followUpsOfMessage,
  grillMeCardOfMessage,
  modelKeysOfMessage,
  replyChipsOfMessage,
  setupConnectionsOfMessage,
  workflowCardOfMessage,
} from '@/lib/chat/turn-parts'
import { repliedAtOf } from '@/lib/dashboards/card-reads'
import { threadPartsOf } from '@/lib/proactive/thread-parts'
import type { Brief, Calibration } from '@/lib/proactive/types'
import { cn } from '@/lib/utils'
import type {
  TurnBlueprintApproval,
  TurnChangeTimeline,
  TurnConnectApp,
  TurnDashboardCard,
  TurnFollowUp,
  TurnGrillMeCard,
  TurnModelKey,
  TurnSetupConnection,
  TurnWorkflowCard,
} from '@/types'

import type { HostChatMessage } from '../chat'
import { replySourceOf, type ReplySource } from '../internal/reply-source'
import { checkedSkip, handlerOf, type ReplyExtraKind, type ReplyExtrasProps } from './proactive-props'

/** The spacing inside a group of cards, and between follow-up lines, as Studio's own groups have it. */
const CARDS_CLASS = 'space-y-2'
const LINES_CLASS = 'space-y-1'
const NOT_SENT = 'the reply was not sent: a turn is running'
const NONE: readonly never[] = Object.freeze([])

/** What one reply carries beyond its words, less the kinds the theme draws itself. */
interface ReplyExtrasPlan {
  readonly brief: Brief | null
  readonly suggestionIds: readonly string[]
  readonly connectApps: readonly TurnConnectApp[]
  readonly modelKeys: readonly TurnModelKey[]
  readonly setupConnections: readonly TurnSetupConnection[]
  readonly dashboardCard: TurnDashboardCard | null
  readonly workflow: TurnWorkflowCard | null
  readonly changeTimeline: TurnChangeTimeline | null
  readonly blueprintApproval: TurnBlueprintApproval | null
  readonly grillMe: TurnGrillMeCard | null
  readonly calibration: Calibration | null
  readonly followUps: readonly TurnFollowUp[]
  readonly chips: readonly string[]
}

/** The reply's extras as Studio reads them; chips only with a way to send one. */
function planOf({ message }: ReplySource, skipped: ReadonlySet<ReplyExtraKind>, canReply: boolean): ReplyExtrasPlan | null {
  if (message.role !== 'assistant') return null
  const thread = threadPartsOf(message)
  const shows = (kind: ReplyExtraKind) => !skipped.has(kind)
  return {
    brief: shows('brief') ? thread.brief : null,
    suggestionIds: shows('suggestion') ? thread.suggestionIds : NONE,
    connectApps: shows('connect_app') ? connectAppsOfMessage(message) : NONE,
    modelKeys: modelKeysOfMessage(message),
    setupConnections: setupConnectionsOfMessage(message),
    dashboardCard: dashboardCardOfMessage(message) ?? null,
    workflow: workflowCardOfMessage(message) ?? null,
    changeTimeline: changeTimelineOfMessage(message) ?? null,
    blueprintApproval: blueprintApprovalOfMessage(message) ?? null,
    grillMe: grillMeCardOfMessage(message) ?? null,
    calibration: shows('calibration') ? (thread.calibration ?? null) : null,
    followUps: shows('follow_up') ? followUpsOfMessage(message) : NONE,
    chips: shows('reply_chips') && canReply ? (replyChipsOfMessage(message) ?? NONE) : NONE,
  }
}

function isEmpty(plan: ReplyExtrasPlan): boolean {
  const lists = [plan.suggestionIds, plan.connectApps, plan.modelKeys, plan.setupConnections, plan.followUps, plan.chips]
  const cards = [
    plan.brief,
    plan.calibration,
    plan.dashboardCard,
    plan.workflow,
    plan.changeTimeline,
    plan.blueprintApproval,
    plan.grillMe,
  ]
  return cards.every((card) => card === null) && lists.every((list) => list.length === 0)
}

/** The theme's `onReply` as the host's chips take it: a false answer (nothing was sent) gives the chips back. */
function chipReply(reply: (text: string) => unknown) {
  return (text: string): Promise<never> | undefined => (reply(text) === false ? Promise.reject(new Error(NOT_SENT)) : undefined)
}

/**
 * True when a card ReplyExtras draws for this message holds the reply's words (the day's brief, or the calibration), so
 * a theme that places ReplyExtras does not draw `message.text` for it as well. `skip` is the same list the theme gives
 * ReplyExtras: a kind it skips is not counted. False for a message the chat area did not hand out. It is Studio's own
 * decision: threadPartsOf drops the text part exactly when it finds a Brief@1 or a Calibration@1.
 */
export function replyWordsAreInExtras(message: HostChatMessage, skip?: readonly ReplyExtraKind[]): boolean {
  const skipped = checkedSkip(skip, 'replyWordsAreInExtras')
  const source = replySourceOf(message)
  if (source === null) return false
  const { brief, calibration } = threadPartsOf(source.message)
  return (brief !== null && !skipped.has('brief')) || (calibration !== undefined && !skipped.has('calibration'))
}

/** The host's cards under one of Auto's replies, for what it carries, less the kinds the theme draws itself. */
export function ReplyExtras({ message, skip, onReply, className }: ReplyExtrasProps): ReactElement | null {
  const reply = handlerOf(onReply, 'ReplyExtras', 'onReply')
  const skipped = useMemo(() => checkedSkip(skip, 'ReplyExtras'), [skip])
  const source = replySourceOf(message)
  const plan = useMemo(() => (source ? planOf(source, skipped, reply !== undefined) : null), [source, skipped, reply])
  if (source === null || plan === null || isEmpty(plan)) return null
  const cards = cn(CARDS_CLASS, className)
  return (
    <>
      <BriefAndSuggestionCards brief={plan.brief} suggestionIds={plan.suggestionIds} className={cards} />
      {plan.connectApps.length > 0 ? <ThreadConnectApps apps={plan.connectApps} className={cards} /> : null}
      {plan.modelKeys.length > 0 ? <ThreadModelKeys keys={plan.modelKeys} className={cards} /> : null}
      {plan.setupConnections.length > 0 ? <ThreadSetupConnections setups={plan.setupConnections} className={cards} /> : null}
      {plan.dashboardCard ? (
        <ThreadDashboardCard card={plan.dashboardCard} chatId={source.chatId} repliedAt={repliedAtOf(source.message)} className={cards} />
      ) : null}
      {plan.workflow ? <ThreadWorkflow card={plan.workflow} className={cards} /> : null}
      {plan.changeTimeline ? <ThreadChangeTimeline timeline={plan.changeTimeline} className={cards} /> : null}
      {plan.blueprintApproval ? <ThreadBlueprintApproval card={plan.blueprintApproval} className={cards} /> : null}
      {plan.grillMe ? (
        <ThreadGrillMe
          card={plan.grillMe}
          chatId={source.chatId}
          isReadonly={reply === undefined}
          send={reply}
          className={cards}
        />
      ) : null}
      {plan.calibration ? (
        <ThreadCalibration
          chatId={source.chatId}
          calibration={plan.calibration}
          isReadonly={reply === undefined}
          send={reply}
          className={cards}
        />
      ) : null}
      {plan.followUps.length > 0 ? (
        <FollowUpLines chatId={source.chatId} followUps={plan.followUps} className={cn(LINES_CLASS, className)} />
      ) : null}
      {reply && plan.chips.length > 0 ? (
        <HostReplyChips chips={plan.chips} latest onReply={chipReply(reply)} className={className} />
      ) : null}
    </>
  )
}

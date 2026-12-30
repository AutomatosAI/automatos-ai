'use client'

/**
 * PRD-256 US-001 (FX-001) — a reply with its receipts above it.
 *
 * The receipts block (what the turn's calls did, and the lines the platform puts above the
 * reply) sits directly above the assistant's bubble, aligned with it: live from the reply's
 * `receipts` (lib/chat/use-chat-with-receipts.ts), reloaded from its saved part. `Message`,
 * far over the component-length limit, is not touched; the chat page renders this in its place.
 * A message from before PRD-256, and every user message, renders exactly as `Message` does.
 *
 * PRD-264 EUAI-09 (Art. 50(2)): every assistant message is marked machine-readable as
 * AI-generated: `data-ai-generated="true"` on the plain block that holds it (no class, so
 * the list's spacing and the message's own layout are unchanged).
 *
 * PRD-268 US-W01b: an assistant message's `brief@1` and `suggestion@1` parts draw as cards under it
 * (components/proactive/thread-cards.tsx), outside the AI-generated block, so their controls sit outside it and
 * each card marks Auto's words itself. `Message` gets a copy without those parts, and without the text part when
 * the brief card holds the prose (lib/proactive/thread-parts.ts). A message with neither renders as before.
 *
 * PRD-268 US-W03a: each message rendered here is registered as its chat's newest until a newer one renders
 * (components/proactive/newest-message.ts), and an assistant message's reply chips (lib/chat/turn-parts.ts) go to
 * ThreadCards, which draws them while it is the newest.
 *
 * PRD-268 US-W03b: the follow-ups an assistant message's turn scheduled (its live `followUps`, else its `follow_up@1`
 * parts) go to ThreadCards too, which draws a line for each that the caller's own list holds.
 *
 * PRD-268 US-W06: an assistant message's `calibration@1` part goes to ThreadCards as the calibration card, and its text
 * part steps aside (the card holds the lines: lib/proactive/thread-parts.ts).
 *
 * PRD-286 W4: the apps an assistant message asked the person to connect (its live `connectApps`, else its
 * `connect_app@1` parts) go to ThreadCards as inline connect cards.
 *
 * PRD-287 D12: the providers an assistant message asked the person to add a key for (its live `modelKeys`, else its
 * `model_key@1` parts) go to ThreadCards as the shared key card, one each, in order.
 *
 * PRD-300 US-213: a dashboard Auto drafted in the turn (its live `dashboardDraft`) is offered under the reply as a card
 * that opens it (components/dashboards/draft/draft-card.tsx: a manager's, while dashboards are on).
 *
 * PRD-300 (owner's decision of 13 Dec 2026): the dashboard tile an assistant message drew (its live `dashboardCard`,
 * else its `dashboard_card@1` part) goes to ThreadCards with its chat and the reply's time, which says when its figures
 * are read.
 *
 * PRD-306: the interview an assistant message asked (its live `grillMeCard`, else its `grill_me_card@1` part) goes to
 * ThreadCards with its chat.
 */
import { memo, useMemo } from 'react'
import { DashboardDraftCard } from '@/components/dashboards/draft/draft-card'
import { Message, type MessageProps } from './message'
import { ReceiptsBlock } from './receipts-block'
import { receiptsOf } from '@/lib/chat/receipts'
import {
  blueprintApprovalOfMessage,
  changeTimelineOfMessage,
  connectAppsOfMessage,
  dashboardCardOfMessage,
  deliverableCardsOfMessage,
  followUpsOfMessage,
  grillMeCardOfMessage,
  modelKeysOfMessage,
  replyChipsOfMessage,
  setupConnectionsOfMessage,
  turnPartsOf,
  type LiveTurnParts,
  workflowCardOfMessage,
} from '@/lib/chat/turn-parts'
import { repliedAtOf } from '@/lib/dashboards/card-reads'
import type { FollowUpLinesProps } from '@/components/proactive/follow-up-line'
import { useRenderedMessage } from '@/components/proactive/newest-message'
import { ThreadCards } from '@/components/proactive/thread-cards'
import type { ThreadBlueprintApprovalProps } from '@/components/proactive/thread-blueprint-approval'
import type { ThreadCalibrationProps } from '@/components/proactive/thread-calibration'
import type { ThreadChangeTimelineProps } from '@/components/proactive/thread-change-timeline'
import type { ThreadConnectAppsProps } from '@/components/proactive/thread-connect-apps'
import type { ThreadDashboardCardProps } from '@/components/proactive/thread-dashboard-card'
import type { ThreadWorkflowProps } from '@/components/proactive/thread-workflow'
import type { ThreadDeliverablesProps } from '@/components/proactive/thread-deliverables'
import type { ThreadGrillMeProps } from '@/components/proactive/thread-grill-me'
import type { ThreadModelKeysProps } from '@/components/proactive/thread-model-keys'
import type { ThreadSetupConnectionsProps } from '@/components/proactive/thread-setup-connections'
import type { ThreadReplyChipsProps } from '@/components/proactive/thread-reply-chips'
import { threadPartsOf, type ThreadParts } from '@/lib/proactive/thread-parts'

function MessageAndReceipts(props: MessageProps) {
  const { message } = props
  const receipts = message.role === 'assistant' ? receiptsOf(message) : undefined
  if (!receipts) return <Message {...props} />
  return (
    <div className="space-y-2" data-testid="message-with-receipts">
      {/* the avatar's width and gap (w-8 + space-x-3), so the block lines up with the bubble */}
      <div className="max-w-[92%] space-y-2 pl-11">
        <ReceiptsBlock receipts={receipts} above={message.receiptsAbove} />
      </div>
      <Message {...props} />
    </div>
  )
}

const EMPTY_TURN_PARTS: LiveTurnParts = {}

/** The reply chips a message offers, and where it sits; none when it offers none. */
function threadReplyChips({ chatId, message }: MessageProps, saved: LiveTurnParts): ThreadReplyChipsProps | undefined {
  const chips = replyChipsOfMessage(message, saved)
  return chips ? { chatId, messageId: message.id, chips } : undefined
}

/** The follow-ups a message's turn scheduled, with its chat; none when it scheduled none. */
function threadFollowUps({ chatId, message }: MessageProps, saved: LiveTurnParts): FollowUpLinesProps | undefined {
  const followUps = followUpsOfMessage(message, saved)
  return followUps.length > 0 ? { chatId, followUps } : undefined
}

/** The apps a message asked the person to connect; none when it asked for none. */
function threadConnectApps({ message }: MessageProps, saved: LiveTurnParts): ThreadConnectAppsProps | undefined {
  const apps = connectAppsOfMessage(message, saved)
  return apps.length > 0 ? { apps } : undefined
}

/** The providers a message asked a key for; none when it asked for none. */
function threadModelKeys({ message }: MessageProps, saved: LiveTurnParts): ThreadModelKeysProps | undefined {
  const keys = modelKeysOfMessage(message, saved)
  return keys.length > 0 ? { keys } : undefined
}

/** Track B (IDEA-068): guided setup cards offered under a reply. */
function threadSetupConnections({ message }: MessageProps, saved: LiveTurnParts): ThreadSetupConnectionsProps | undefined {
  const setups = setupConnectionsOfMessage(message, saved)
  return setups.length > 0 ? { setups } : undefined
}

/** The Deliverables a message's turn produced (live or reloaded from `deliverable_card@1`). */
function threadDeliverables({ message }: MessageProps, saved: LiveTurnParts): ThreadDeliverablesProps | undefined {
  const deliverables = deliverableCardsOfMessage(message, saved)
  return deliverables.length > 0 ? { deliverables } : undefined
}

/** The dashboard tile a message drew, with its chat and when it was made; none when it drew none. */
function threadDashboardCard({ chatId, message }: MessageProps, saved: LiveTurnParts): ThreadDashboardCardProps | undefined {
  const card = dashboardCardOfMessage(message, saved)
  return card ? { card, chatId, repliedAt: repliedAtOf(message) } : undefined
}

/** The workflow a message drafted or offers to start; none when it has none. */
function threadWorkflow({ message }: MessageProps, saved: LiveTurnParts): ThreadWorkflowProps | undefined {
  const card = workflowCardOfMessage(message, saved)
  return card ? { card } : undefined
}

/** PRD-326: the PDLC Change Timeline card under a reply (`change_timeline@1`). */
function threadChangeTimeline({ message }: MessageProps, saved: LiveTurnParts): ThreadChangeTimelineProps | undefined {
  const timeline = changeTimelineOfMessage(message, saved)
  return timeline ? { timeline } : undefined
}

/** PRD-326 Wave 2A: unified pre-prod Blueprint Approval card under a reply (`blueprint_approval@1`). */
function threadBlueprintApproval(
  { message }: MessageProps,
  saved: LiveTurnParts,
): ThreadBlueprintApprovalProps | undefined {
  const card = blueprintApprovalOfMessage(message, saved)
  return card ? { card } : undefined
}

/** The interview a message asked, with its chat; none when it asked none. */
function threadGrillMe({ chatId, message }: MessageProps): ThreadGrillMeProps | undefined {
  const card = grillMeCardOfMessage(message)
  return card ? { card, chatId } : undefined
}

/** The calibration a message carries, with its chat; none when it carries none. */
function threadCalibration({ chatId }: MessageProps, { calibration }: ThreadParts): ThreadCalibrationProps | undefined {
  return calibration ? { chatId, calibration } : undefined
}

export const MessageWithReceipts = memo(function MessageWithReceipts(props: MessageProps) {
  const thread = useMemo(() => threadPartsOf(props.message), [props.message])
  const savedTurnParts = useMemo(
    () => (props.message.role === 'assistant' ? turnPartsOf(props.message.parts) : EMPTY_TURN_PARTS),
    [props.message.role, props.message.parts],
  )
  useRenderedMessage(props.chatId, props.message.id)
  if (props.message.role !== 'assistant') return <MessageAndReceipts {...props} />
  return (
    <>
      <div data-ai-generated="true" data-testid="ai-generated-message">
        <MessageAndReceipts {...props} message={thread.message} />
      </div>
      <ThreadCards
        brief={thread.brief}
        suggestionIds={thread.suggestionIds}
        replyChips={threadReplyChips(props, savedTurnParts)}
        followUps={threadFollowUps(props, savedTurnParts)}
        calibration={threadCalibration(props, thread)}
        connectApps={threadConnectApps(props, savedTurnParts)}
        modelKeys={threadModelKeys(props, savedTurnParts)}
        setupConnections={threadSetupConnections(props, savedTurnParts)}
        deliverables={threadDeliverables(props, savedTurnParts)}
        dashboardCard={threadDashboardCard(props, savedTurnParts)}
        workflow={threadWorkflow(props, savedTurnParts)}
        changeTimeline={threadChangeTimeline(props, savedTurnParts)}
        blueprintApproval={threadBlueprintApproval(props, savedTurnParts)}
        grillMe={threadGrillMe(props)}
      />
      {props.message.dashboardDraft && (
        <DashboardDraftCard draft={props.message.dashboardDraft} chatId={props.chatId} />
      )}
    </>
  )
})

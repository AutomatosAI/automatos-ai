'use client'

/**
 * PRD-268 §6.5.1, §6.12.4, K17 (US-W01b) — the cards an Auto-thread message carries: the day's brief and the
 * suggestions it delivered.
 *
 * `MessageWithReceipts` draws these under the message, outside its data-ai-generated fence, so Start, Hide and the
 * thumbs sit outside it and each card marks Auto's own words. The brief card draws from its `brief@1` part. A
 * suggestion card draws from the open list (hooks/use-suggestions.ts) by the id its `suggestion@1` part names, so its
 * state is the live one and survives a reload: while the suggestion is open it has Start and Hide; once it is decided
 * (here, on the phone, on the Command Center or by expiry) its card goes and the message's text stays. A card just
 * started here stays in its place for "Started. Auto is on it." (use-suggested-list.ts). Start is never the thread's
 * ink primary: the line pinned above the composer holds it. The suggestion that line shows has its Start and Hide
 * there, so its card here steps aside until the line hides (mission-suggestion-presence.ts).
 *
 * US-W02: the brief card has Listen, the host's BriefVoice reading this brief's own `spoken` words (the server voice,
 * the browser's speech on a refusal code; it never plays until pressed), beside its thumbs (the digest feedback route,
 * the brief's state_hash).
 *
 * PRD-268 US-W03a: a message that offers reply chips has them last, while it is the chat's newest message
 * (thread-reply-chips.tsx); a tap sends one as the person's message.
 *
 * PRD-268 US-W03b: a message whose turn scheduled follow-ups has a line for each, above its chips
 * (follow-up-line.tsx): "Follow-up at 15:10 · Cancel" while pending, from the caller's own list.
 *
 * PRD-268 US-W06: a message that carries the person's calibration (`calibration@1`) has its card, with Reject, Sounds
 * right and Something's off, and its live state from the server (thread-calibration.tsx).
 *
 * PRD-286 W4: a reply that asked the person to connect an app has the inline connect card for each, right under its
 * cards (thread-connect-apps.tsx), so the person connects without leaving the conversation.
 *
 * PRD-287 D12: a reply that asked the person to add a key has the shared key card for each provider, right under its
 * connect cards (thread-model-keys.tsx), so the person adds the key without leaving the conversation.
 *
 * PRD-300 (owner's decision of 13 Dec 2026): a reply that drew a dashboard tile has the card, right under its key cards
 * (thread-dashboard-card.tsx), with its figures and "Add to a dashboard".
 *
 * Theme SDK 1.6.0: a theme's `cards.ReplyExtras` (lib/theme-sdk/host-cards/reply-extras.tsx) draws the same pieces in
 * the same order, without Studio's alignment: each piece takes its wrapper's class, Studio's by default.
 */
import type { ReactNode } from 'react'
import { BriefVoice } from '@/components/voice/brief-voice'
import { useSuggestions } from '@/hooks/use-suggestions'
import type { Brief, Suggestion } from '@/lib/proactive/types'
import { BriefCard } from './brief-card'
import { FollowUpLines, type FollowUpLinesProps } from './follow-up-line'
import { usePinnedSuggestionIds } from './mission-suggestion-presence'
import { SuggestionCard } from './suggestion-card'
import { ThreadConnectApps, type ThreadConnectAppsProps } from './thread-connect-apps'
import { ThreadModelKeys, type ThreadModelKeysProps } from './thread-model-keys'
import { ThreadSetupConnections, type ThreadSetupConnectionsProps } from './thread-setup-connections'
import { ThreadDashboardCard, type ThreadDashboardCardProps } from './thread-dashboard-card'
import { ThreadGrillMe, type ThreadGrillMeProps } from './thread-grill-me'
import { ThreadDeliverables, type ThreadDeliverablesProps } from './thread-deliverables'
import { ThreadCalibration, type ThreadCalibrationProps } from './thread-calibration'
import { ThreadBlueprintApproval, type ThreadBlueprintApprovalProps } from './thread-blueprint-approval'
import { ThreadChangeTimeline, type ThreadChangeTimelineProps } from './thread-change-timeline'
import { ThreadWorkflow, type ThreadWorkflowProps } from './thread-workflow'
import { ThreadReplyChips, type ThreadReplyChipsProps } from './thread-reply-chips'
import { useKeptStarted, withKept } from './use-suggested-list'

/** The avatar's width and gap (w-8 + space-x-3), so a card lines up with the message's bubble. */
const ALIGNED_CLASS = 'max-w-[92%] space-y-2 pl-11'
const NO_SUGGESTIONS: readonly Suggestion[] = Object.freeze([])

export interface ThreadCardsProps {
  readonly brief: Brief | null
  readonly suggestionIds: readonly string[]
  /** US-W03a: the reply chips the message offers, with its chat and its id. */
  readonly replyChips?: ThreadReplyChipsProps
  /** US-W03b: the follow-ups the message's turn scheduled, with its chat; none when it scheduled none. */
  readonly followUps?: FollowUpLinesProps
  /** US-W06: the calibration the message carries, with its chat; none when it carries none. */
  readonly calibration?: ThreadCalibrationProps
  /** PRD-286 W4: the apps the reply asked the person to connect; none when it asked for none. */
  readonly connectApps?: ThreadConnectAppsProps
  /** PRD-287 D12: the providers the reply asked a key for; none when it asked for none. */
  readonly modelKeys?: ThreadModelKeysProps
  /** Track B (IDEA-068): guided setup cards the reply offered (`setup_connection@1`). */
  readonly setupConnections?: ThreadSetupConnectionsProps
  /** PRD-304 Wave 1: persistent Deliverable cards created in the turn (`deliverable_card@1`). */
  readonly deliverables?: ThreadDeliverablesProps
  /** PRD-300: the dashboard tile the reply drew, with its chat; none when it drew none. */
  readonly dashboardCard?: ThreadDashboardCardProps
  /** PRD-306: the interview the reply asked, with its chat; none when it asked none. */
  readonly grillMe?: ThreadGrillMeProps
  /** PRD-320: the workflow the reply drafted or offers to start; none on a read-only chat. */
  readonly workflow?: ThreadWorkflowProps
  /** PRD-326: the live PDLC Change Timeline card (`change_timeline@1`). */
  readonly changeTimeline?: ThreadChangeTimelineProps
  /** PRD-326 Wave 2A: unified pre-prod Automation Blueprint approval card (`blueprint_approval@1`). */
  readonly blueprintApproval?: ThreadBlueprintApprovalProps
}

function Aligned({ className, children }: { readonly className: string; readonly children: ReactNode }) {
  return (
    <div className={className} data-testid="thread-cards">
      {children}
    </div>
  )
}

/** The brief's card, with Listen reading the brief's own spoken words. */
function ThreadBrief({ brief }: { readonly brief: Brief }) {
  return <BriefCard brief={brief} listen={<BriefVoice spoken={brief.spoken} />} />
}

interface WithSuggestionsProps {
  readonly brief: Brief | null
  readonly ids: readonly string[]
  readonly className: string
}

/**
 * The brief, if any, then each named suggestion that is open (or was just started here) and not pinned above the
 * composer; nothing when none shows.
 */
function WithSuggestions({ brief, ids, className }: WithSuggestionsProps) {
  const { data } = useSuggestions()
  const { kept, keep } = useKeptStarted()
  const pinned = usePinnedSuggestionIds()
  const shown = withKept(data ?? NO_SUGGESTIONS, kept)
  const cards = ids
    .filter((id) => !pinned.includes(id))
    .map((id) => shown.find((open) => open.id === id))
    .filter((suggestion): suggestion is Suggestion => suggestion !== undefined)
  if (brief === null && cards.length === 0) return null
  return (
    <Aligned className={className}>
      {brief !== null ? <ThreadBrief brief={brief} /> : null}
      {cards.map((suggestion) => (
        <SuggestionCard key={suggestion.id} suggestion={suggestion} primary={false} onStarted={() => keep(suggestion, 0)} />
      ))}
    </Aligned>
  )
}

export interface BriefAndSuggestionCardsProps extends Pick<ThreadCardsProps, 'brief' | 'suggestionIds'> {
  /** The wrapper's class: by default Studio's, lined up with the message's bubble (a theme's ReplyExtras passes its own). */
  readonly className?: string
}

/** A message's brief and suggestion cards, lined up with its bubble; nothing when it carries neither. */
export function BriefAndSuggestionCards({ brief, suggestionIds, className = ALIGNED_CLASS }: BriefAndSuggestionCardsProps) {
  if (suggestionIds.length > 0) return <WithSuggestions brief={brief} ids={suggestionIds} className={className} />
  if (brief === null) return null
  return (
    <Aligned className={className}>
      <ThreadBrief brief={brief} />
    </Aligned>
  )
}

/** A message's cards, its deliverable cards, its connect cards, its key cards, its dashboard tile, its workflow, its interview,
 * its calibration, its follow-up lines, then its reply chips while it is the chat's newest; nothing when it carries none. */
export function ThreadCards(props: ThreadCardsProps) {
  const {
    brief,
    suggestionIds,
    replyChips,
    followUps,
    calibration,
    connectApps,
    modelKeys,
    setupConnections,
    deliverables,
    dashboardCard,
    grillMe,
    workflow,
    changeTimeline,
    blueprintApproval,
  } = props
  return (
    <>
      <BriefAndSuggestionCards brief={brief} suggestionIds={suggestionIds} />
      {deliverables ? <ThreadDeliverables {...deliverables} /> : null}
      {connectApps ? <ThreadConnectApps {...connectApps} /> : null}
      {modelKeys ? <ThreadModelKeys {...modelKeys} /> : null}
      {setupConnections ? <ThreadSetupConnections {...setupConnections} /> : null}
      {dashboardCard ? <ThreadDashboardCard {...dashboardCard} /> : null}
      {workflow ? <ThreadWorkflow {...workflow} /> : null}
      {changeTimeline ? <ThreadChangeTimeline {...changeTimeline} /> : null}
      {blueprintApproval ? <ThreadBlueprintApproval {...blueprintApproval} /> : null}
      {grillMe ? <ThreadGrillMe {...grillMe} /> : null}
      {calibration ? <ThreadCalibration {...calibration} /> : null}
      {followUps ? <FollowUpLines {...followUps} /> : null}
      {replyChips ? <ThreadReplyChips {...replyChips} /> : null}
    </>
  )
}

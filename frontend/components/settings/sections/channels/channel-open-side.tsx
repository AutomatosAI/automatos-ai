'use client'

/**
 * PRD-293 US-209, US-407 — the side column of an opened channel: its facts (the account it is connected as,
 * when it was connected, its last message, how many messages, what happens to a message that comes in), its
 * last Test, and what uses it (Auto's questions, notification events, its default agent). Read once; nothing
 * here takes part in a save.
 */
import type { ConnectedChannel } from '@/components/settings/channels/channel-types'
import { SideCard } from '@/components/settings/parts/section-frame'

import { defaultAgentName, incomingWords, momentWords, notifiedEvents } from './channel-facts'
import {
  AUTO_QUESTIONS, CONNECTED_AS_LABEL, CONNECTED_AT_LABEL, DEFAULT_AGENT, FACTS_TITLE, INCOMING_LABEL,
  LAST_MESSAGE_LABEL, MESSAGES_LABEL, NONE_YET, NOTHING_USES, NOTIFICATIONS, NOT_NAMED, NOT_TESTED, SENT_HERE,
  USED_BY_TITLE, eventsWord,
} from './copy'
import { Fact, FactList, LastTestCard, SIDE_LINE_CLASS } from './side-parts'

function UsedBy({ channel }: { readonly channel: ConnectedChannel }) {
  const agent = defaultAgentName(channel)
  const events = notifiedEvents(channel)
  const questions = (channel.used_by ?? []).some((use) => use.use === 'auto_questions')
  if (!agent && events === 0 && !questions) return <p className={SIDE_LINE_CLASS}>{NOTHING_USES}</p>
  return (
    <FactList>
      {questions && <Fact label={AUTO_QUESTIONS} value={SENT_HERE} />}
      {events > 0 && <Fact label={NOTIFICATIONS} value={eventsWord(events)} />}
      {agent && <Fact label={DEFAULT_AGENT} value={agent} />}
    </FactList>
  )
}

export function ChannelOpenSide({ channel }: { readonly channel: ConnectedChannel }) {
  const incoming = incomingWords(channel)
  return (
    <>
      <SideCard title={FACTS_TITLE} testId="channel-facts">
        <FactList>
          <Fact label={CONNECTED_AS_LABEL} value={channel.connected_as ?? NOT_NAMED} />
          <Fact label={CONNECTED_AT_LABEL} value={momentWords(channel.created_at) ?? NONE_YET} />
          <Fact label={LAST_MESSAGE_LABEL} value={momentWords(channel.last_activity_at) ?? NONE_YET} />
          <Fact label={MESSAGES_LABEL} value={String(channel.message_count ?? 0)} />
          {incoming && <Fact label={INCOMING_LABEL} value={incoming} />}
        </FactList>
      </SideCard>
      <LastTestCard test={channel.last_test ?? null} none={NOT_TESTED} />
      <SideCard title={USED_BY_TITLE} testId="channel-used-by">
        <UsedBy channel={channel} />
      </SideCard>
    </>
  )
}

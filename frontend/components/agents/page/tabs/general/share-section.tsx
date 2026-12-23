'use client'

/**
 * PRD-291 §4.3, US-106 — Share to Marketplace, moved from the Details popup's menu. It asks once, in place (no
 * box of its own): the button turns into the question with Share and Cancel. Share sends today's call
 * (`useSubmitToMarketplace`, `POST /api/marketplace/submit`), whose hook says how it went. Not drawn for a
 * viewer. No edition hides it today, and none does here.
 */
import { useState } from 'react'
import { Share2 } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { useSubmitToMarketplace } from '@/hooks/use-marketplace-api'
import type { PageAgent } from '../../agent-page-types'
import { READABLE_CLASS } from '@/components/shared/page/columns'
import * as copy from './general-copy'
import { shareRequest } from './general-model'

export interface ShareSectionProps {
  readonly agent: PageAgent
  /** The agent's saved category (the settings form's `saved.agent_type`). */
  readonly savedCategory: string
}

function ShareQuestion({ name, pending, onShare, onCancel }: {
  name: string
  pending: boolean
  onShare(): void
  onCancel(): void
}) {
  return (
    <div className="flex flex-col gap-3" role="group" aria-labelledby="agent-general-share-question">
      <p id="agent-general-share-question" className="text-sm font-medium text-foreground">{copy.shareQuestion(name)}</p>
      <p className={`text-xs text-muted-foreground ${READABLE_CLASS}`}>{copy.SHARE_APPROVAL}</p>
      <div className="flex flex-wrap gap-2">
        <Button type="button" onClick={onShare} disabled={pending}>{pending ? copy.SHARING : copy.SHARE_CONFIRM}</Button>
        <Button type="button" variant="outline" onClick={onCancel} disabled={pending}>{copy.CANCEL}</Button>
      </div>
    </div>
  )
}

export function ShareSection({ agent, savedCategory }: ShareSectionProps) {
  const [asking, setAsking] = useState(false)
  // react-query 4: a mutation in flight is `isLoading` (the Details popup read `isPending`, which v4 lacks).
  const { mutate: submit, isLoading: sharing } = useSubmitToMarketplace()
  const onShare = () => submit(shareRequest(agent, savedCategory), { onSuccess: () => setAsking(false) })
  return (
    <section
      className="flex min-w-0 flex-col gap-4 rounded-md border border-border px-5 py-4"
      aria-labelledby="agent-general-share"
      data-testid="agent-share"
    >
      <div className="flex flex-col gap-1">
        <h2 id="agent-general-share" className="text-[15px] font-medium text-foreground">{copy.SHARE_HEADING}</h2>
        <p className={`text-xs text-muted-foreground ${READABLE_CLASS}`}>{copy.SHARE_BODY}</p>
      </div>
      {asking ? (
        <ShareQuestion name={agent.name} pending={sharing} onShare={onShare} onCancel={() => setAsking(false)} />
      ) : (
        <Button type="button" variant="outline" className="shrink-0 self-start" onClick={() => setAsking(true)}>
          <Share2 className="mr-2 h-4 w-4" aria-hidden="true" />
          {copy.SHARE_ACTION}
        </Button>
      )}
    </section>
  )
}

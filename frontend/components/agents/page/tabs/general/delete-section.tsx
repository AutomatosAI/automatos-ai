'use client'

/**
 * PRD-291 §4.3, US-106 — Delete agent, in a block of its own at the foot of General, with today's confirm
 * (`AgentConfirmDeleteModal`, reused as it is: a box to tick before Delete works; it makes the delete call,
 * `useDeleteAgent`, and says how it went). After the delete, the page's unsaved changes are discarded and the
 * person goes to the Roster: the move waits for the page to read as clean, so the leave question is not asked
 * about an agent that no longer exists. Not drawn for a viewer.
 */
import { useEffect, useState } from 'react'
import { Trash2 } from 'lucide-react'

import { AgentConfirmDeleteModal } from '@/components/agents/agent-confirm-delete-modal'
import { Button } from '@/components/ui/button'
import { ROSTER_HREF } from '@/lib/agents/agent-address'
import { useAgentPage } from '../../agent-page-context'
import { READABLE_CLASS } from '@/components/shared/page/columns'
import { useDraft } from '@/components/shared/page/draft/draft-registry'
import * as copy from './general-copy'

/** Once deleted: discard every unsaved part, then go to the Roster when the page reads as clean. */
function useLeaveAfterDelete() {
  const { navigate } = useAgentPage()
  const { dirty, discardAll } = useDraft()
  const [deleted, setDeleted] = useState(false)
  useEffect(() => {
    if (!deleted || dirty) return
    setDeleted(false)
    navigate(ROSTER_HREF)
  }, [deleted, dirty, navigate])
  return () => {
    discardAll()
    setDeleted(true)
  }
}

export function DeleteSection() {
  const { agentId, agent } = useAgentPage()
  const [confirming, setConfirming] = useState(false)
  const onDeleted = useLeaveAfterDelete()
  return (
    <section
      className="flex min-w-0 flex-col gap-4 rounded-md border border-destructive/45 px-5 py-4"
      aria-labelledby="agent-general-delete"
      data-testid="agent-delete"
    >
      <div className="flex flex-col gap-1">
        <h2 id="agent-general-delete" className="text-[15px] font-medium text-foreground">{copy.DELETE_HEADING}</h2>
        <p className={`text-xs text-muted-foreground ${READABLE_CLASS}`}>{copy.deleteBody(agent.name)}</p>
      </div>
      <Button
        type="button"
        variant="outline"
        className="shrink-0 self-start border-destructive/55 text-destructive hover:bg-destructive/10 hover:text-destructive"
        onClick={() => setConfirming(true)}
      >
        <Trash2 className="mr-2 h-4 w-4" aria-hidden="true" />
        {copy.DELETE_ACTION}
      </Button>
      <AgentConfirmDeleteModal
        agentId={agentId}
        open={confirming}
        onClose={() => setConfirming(false)}
        onDeleted={onDeleted}
      />
    </section>
  )
}

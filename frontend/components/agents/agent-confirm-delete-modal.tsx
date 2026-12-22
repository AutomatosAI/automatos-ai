'use client'

/**
 * What is asked before an agent is deleted, by its name, with a box to tick before Delete works (PRD-315 8.5). The
 * words are what the server does (orchestrator/api/agents.py `delete_agent`): it refuses while a Playbook uses the
 * agent, and sends its unfinished tickets back to the inbox. `useDeleteAgent` says how it went; a refusal keeps the
 * question open.
 */
import { useState } from 'react'

import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { Checkbox } from '@/components/ui/checkbox'
import { Label } from '@/components/ui/label'
import { useAgent, useDeleteAgent } from '@/hooks/use-agent-api'

const DELETE_LINE = 'Its settings, skills, Heartbeat and history are deleted. Its unfinished tickets go back to the inbox. This cannot be undone.'
const TICK = 'I understand that this cannot be undone.'

interface AgentConfirmDeleteModalProps {
  agentId: number | null
  open: boolean
  onClose: () => void
  onDeleted?: () => void
}

interface DeleteAgentQuestionProps {
  agentId: number
  onClose: () => void
  onDeleted?: () => void
}

function DeleteAgentQuestion({ agentId, onClose, onDeleted }: DeleteAgentQuestionProps) {
  const [ticked, setTicked] = useState(false)
  const { data: agent, isLoading } = useAgent(agentId.toString())
  const deleteAgent = useDeleteAgent()
  return (
    <DeleteConfirmation
      open
      onOpenChange={(next) => !next && onClose()}
      title={agent?.name ? `Delete the agent ${agent.name}?` : 'Delete this agent?'}
      description={DELETE_LINE}
      confirmDisabled={!ticked || isLoading}
      onConfirm={async () => {
        await deleteAgent.mutateAsync(agentId.toString())
        onDeleted?.()
      }}
    >
      <div className="flex items-start gap-2">
        <Checkbox id="confirm-delete" checked={ticked} onCheckedChange={(on) => setTicked(on === true)} />
        <Label htmlFor="confirm-delete" className="text-sm leading-5">{TICK}</Label>
      </div>
    </DeleteConfirmation>
  )
}

/** Drawn only while it asks, so the box starts unticked each time. */
export function AgentConfirmDeleteModal({ agentId, open, onClose, onDeleted }: AgentConfirmDeleteModalProps) {
  if (!open || !agentId) return null
  return <DeleteAgentQuestion agentId={agentId} onClose={onClose} onDeleted={onDeleted} />
}

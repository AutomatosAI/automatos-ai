'use client'

/**
 * PRD-287 US-403 — after "Move them too": who moved, each on the model it runs on now, and who did not, each
 * with the server's reason. Words, not colour alone: each list has its title.
 */
import { MOVED_TITLE, NOT_MOVED_TITLE, movedTo, notMovedBecause } from './agent-move-copy'
import type { MoveAnswer } from './agent-move-types'

export function MoveOutcome({ answer }: { answer: MoveAnswer }) {
  return (
    <div className="space-y-2 text-sm" data-testid="move-outcome" role="status">
      {answer.moved.length > 0 && (
        <div data-testid="moved-agents">
          <p className="font-medium">{MOVED_TITLE}</p>
          <ul className="list-disc space-y-0.5 pl-5 text-muted-foreground">
            {answer.moved.map((agent) => (
              <li key={agent.agent_id}>{movedTo(agent.name, agent.model_id, agent.provider_label)}</li>
            ))}
          </ul>
        </div>
      )}
      {answer.not_moved.length > 0 && (
        <div data-testid="not-moved-agents">
          <p className="font-medium text-warning">{NOT_MOVED_TITLE}</p>
          <ul className="list-disc space-y-0.5 pl-5 text-muted-foreground">
            {answer.not_moved.map((agent) => (
              <li key={agent.agent_id}>{notMovedBecause(agent.name, agent.agent_id, agent.reason)}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}

/**
 * Run again (PRD-319 US-109): the server's rerun route, which copies the run's inputs and follows the
 * workspace's approval rule, so a run may wait for a yes before it starts.
 */
import { toast } from 'sonner'

import { useRerunPlaybook, type PlaybookRerunAnswer } from '@/hooks/use-playbook-api'
import type { ActivityFeedItem } from '@/hooks/use-activity-api'

const TOO_MANY = 429

function sayWhatHappened(answer: PlaybookRerunAnswer): void {
  if (answer.status === 'awaiting_approval') {
    toast('Waiting for approval', {
      description: 'This run starts once it is approved. Find it in Needs you on the Command Center.',
    })
    return
  }
  toast.success('Playbook execution started')
}

/** A 429 carries the guard's own sentence inside `detail`; every other refusal is the error's message. */
function refusalWords(error: unknown): string {
  const { status, body, message } = error as Error & { status?: number; body?: { detail?: { detail?: string } } }
  if (status !== TOO_MANY) return message
  return body?.detail?.detail || 'Too many runs at once. Try again in a moment.'
}

export function useRunAgain(item: ActivityFeedItem) {
  const rerun = useRerunPlaybook()
  const runAgain = () => {
    if (item.type !== 'recipe' || !item.source_id) return
    rerun.mutate(
      // A Playbook run's feed id is `recipe-<execution id>` (services/activity_service.py).
      { playbookId: item.source_id, executionId: item.id.replace(/^recipe-/, '') },
      {
        onSuccess: sayWhatHappened,
        onError: (error) => toast.error('The run did not start', { description: refusalWords(error) }),
      },
    )
  }
  return { runAgain, isLoading: rerun.isLoading }
}

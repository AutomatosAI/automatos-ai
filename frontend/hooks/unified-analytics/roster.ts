import type { QueryClient } from '@tanstack/react-query'

import { AGENTS_KEY, fetchAllAgents } from '../agent-roster'
import { wsScope } from './shared'

const FRESH_FOR_MS = 60_000

/**
 * The agents Analytics counts and names, per workspace on screen (an admin can look at another one). In the agents'
 * family of keys, so creating, changing or deleting an agent makes the next Analytics read ask again.
 */
export const analyticsRosterKey = () => [...AGENTS_KEY, 'analytics', wsScope()] as const

/**
 * The agents behind the Analytics figures, read once for every hook that needs them: hooks that ask at the same time
 * share one request, and one that asks within the minute takes the same answer.
 */
export function readRoster(client: QueryClient): Promise<any[]> {
  return client.fetchQuery({
    queryKey: analyticsRosterKey(),
    queryFn: () => fetchAllAgents(),
    staleTime: FRESH_FOR_MS,
  })
}

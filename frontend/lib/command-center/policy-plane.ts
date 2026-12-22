/**
 * PRD-192: the policy plane's stage, as `GET /api/governance/status` says it. `shadow` watches every action and blocks
 * none, `destructive` enforces for the high-risk ones, `on` enforces for all. A server that sends no stage (one from
 * before it did) says only whether the plane enforces: that reads as `on` or `off`.
 */
import type { GovernanceStatus } from '@/lib/api-client'

export type PolicyStage = NonNullable<GovernanceStatus['policy_plane']['mode']>

/** The stage, or null when the status is not here (loading, or not a workspace admin). */
export function policyStage(status: GovernanceStatus | undefined): PolicyStage | null {
  const plane = status?.policy_plane
  if (!plane) return null
  return plane.mode ?? (plane.enforcing ? 'on' : 'off')
}

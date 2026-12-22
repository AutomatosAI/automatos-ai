/**
 * The workspace's Mission numbers for a period, as `GET /api/missions/stats` counts them
 * (`orchestrator/services/mission_stats.py`: the one count and rate, PRD-315 3.2).
 */
export interface MissionStats {
  readonly total_missions?: number
  readonly finished_missions?: number
  readonly completed_missions?: number
  /** From 0 to 1: completed over finished. */
  readonly success_rate?: number
  readonly avg_duration_minutes?: number | null
}

export interface MissionFigures {
  readonly total: number
  /** Completed, failed or cancelled: what the success rate is of. */
  readonly finished: number
  readonly completed: number
  /** From 0 to 100; null when none has finished, so there is no rate to show. */
  readonly successRate: number | null
  readonly avgDurationMinutes: number | null
}

const PERCENT = 100

export function missionFigures(stats: MissionStats | null): MissionFigures {
  const finished = stats?.finished_missions ?? 0
  return {
    total: stats?.total_missions ?? 0,
    finished,
    completed: stats?.completed_missions ?? 0,
    successRate: finished > 0 ? (stats?.success_rate ?? 0) * PERCENT : null,
    avgDurationMinutes: stats?.avg_duration_minutes ?? null,
  }
}

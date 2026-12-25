'use client'

import { useEffect, type ReactNode } from 'react'
import { useRouter } from 'next/navigation'

import { LoadingState } from '@/components/shared'
import { useMission } from '@/hooks/use-missions-api'
import { workflowRunHref, workflowRunOf } from '@/lib/workflow-links'

/** A Mission's page, or the run's own page when a workflow made the Mission. Every link to a Mission comes through here. */
export function MissionOrRun({ missionId, children }: { missionId: string; children: ReactNode }) {
  const router = useRouter()
  const { data: mission } = useMission(missionId)
  const run = mission ? workflowRunOf(mission) : null
  useEffect(() => {
    if (run) router.replace(workflowRunHref(run) as any)
  }, [router, run])
  return run ? <LoadingState /> : <>{children}</>
}

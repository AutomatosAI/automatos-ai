'use client'

import type { ReactNode } from 'react'
import { motion } from 'framer-motion'

import { useSystemRole } from '@/contexts/role-context'
import { useAnalyticsOverview, usePlanUsage, useRecommendations } from '@/hooks/use-unified-analytics'
import { AnalyticsPlanUsage } from './analytics-plan-usage'
import { AnalyticsRecommendations } from './analytics-recommendations'
import { ChannelActivity } from './channel-activity'
import { HeartbeatActivity } from './heartbeat-activity'
import { OverviewStats } from './overview-stats'
import { FiguresFailed, SomeFiguresFailed } from './read-failed'

interface OverviewProps {
  days: number
}

const RISE_SECONDS = 0.5

function Rise({ delay, children }: { readonly delay: number; readonly children: ReactNode }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: RISE_SECONDS, delay }}
    >
      {children}
    </motion.div>
  )
}

function OverviewFigures({ days }: OverviewProps) {
  const { data, isLoading, refetch } = useAnalyticsOverview(days)
  const retry = () => { void refetch() }
  if (!isLoading && !data) return <FiguresFailed what="Workspace figures" onRetry={retry} />
  return (
    <>
      <SomeFiguresFailed show={data?.someFailed} onRetry={retry} />
      <OverviewStats overview={data} days={days} loading={isLoading} />
    </>
  )
}

export function AnalyticsOverview({ days }: OverviewProps) {
  const { isSuperAdmin } = useSystemRole()
  const planUsage = usePlanUsage()
  const recommendations = useRecommendations()

  return (
    <div className="space-y-6">
      <OverviewFigures days={days} />

      <Rise delay={0.4}>
        <AnalyticsPlanUsage data={planUsage.data} isLoading={planUsage.isLoading} onRetry={() => { void planUsage.refetch() }} />
      </Rise>

      <Rise delay={0.6}>
        <AnalyticsRecommendations
          recommendations={recommendations.data ?? []}
          isLoading={recommendations.isLoading}
          failed={recommendations.isError && !recommendations.data}
          onRetry={() => { void recommendations.refetch() }}
        />
      </Rise>

      {/* The heartbeat route is super_admin only. */}
      {isSuperAdmin && <Rise delay={0.65}><HeartbeatActivity /></Rise>}

      <Rise delay={0.7}><ChannelActivity /></Rise>
    </div>
  )
}

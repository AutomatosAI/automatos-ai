'use client'

/**
 * PRD-290 §4.3 (US-104) — Reports, moved from the old Details popup's Reports tab: the last 30 days' count, and over
 * the latest page (as the popup counted them) how many read OK, how many need attention, the average grade and how
 * many are ungraded; then the reports, newest first. A report opens in the report viewer the Command Center uses.
 * "Show more" adds one page (the popup's "View all" opened the board, which does not filter by agent).
 */
import { useState, type ReactNode } from 'react'

import { ReportViewer } from '@/components/activity/report-viewer'
import { useAgentReports, type AgentReport } from '@/hooks/use-reports-api'
import { formatRelative } from '@/lib/format-relative'
import {
  REPORTS_ATTENTION, REPORTS_AVERAGE_GRADE, REPORTS_EMPTY, REPORTS_FAILED, REPORTS_HEADING, REPORTS_OK,
  REPORTS_TOTAL, REPORTS_UNGRADED, UNGRADED_MARK, gradeOutOfFive, reportsCaption,
} from './activity-copy'
import { hasMoreAfter, pageIndexes } from './paging'
import { formatCount } from './performance-model'
import {
  REPORTS_PAGE_SIZE, reportStatusDot, reportsPageFilters, summarizeReports, type ReportsSummary,
} from './reports-model'
import { ActivitySection, Dot, EmptyLine, SectionFailed, SectionLoading, ShowMore, StatGrid, type Stat } from './section-parts'

const ATTENTION_TONE = 'text-[hsl(var(--warning))]'
const ROW = 'flex items-center gap-3.5 border-t border-border px-4 py-3 first:border-t-0'

function summaryStats(summary: ReportsSummary): readonly Stat[] {
  return [
    { label: REPORTS_TOTAL, value: formatCount(summary.total) },
    { label: REPORTS_OK, value: formatCount(summary.ok) },
    { label: REPORTS_ATTENTION, value: formatCount(summary.attention), tone: summary.attention ? ATTENTION_TONE : undefined },
    { label: REPORTS_AVERAGE_GRADE, value: summary.averageGrade ? gradeOutOfFive(Number(summary.averageGrade)) : UNGRADED_MARK },
    { label: REPORTS_UNGRADED, value: formatCount(summary.ungraded) },
  ]
}

function ReportRow({ report, onOpen }: { report: AgentReport; onOpen: (id: string) => void }) {
  return (
    <li className={ROW} data-testid="report-row">
      <Dot tone={reportStatusDot(report.status)} />
      <button type="button" onClick={() => onOpen(report.id)} className="min-w-0 flex-1 truncate text-left text-sm text-foreground underline-offset-4 hover:underline">
        {report.title}
      </button>
      <span className="min-w-[44px] rounded-md bg-muted px-2 py-0.5 text-center font-mono text-xs font-medium">
        {report.grade ? gradeOutOfFive(report.grade) : UNGRADED_MARK}
      </span>
      <time dateTime={report.created_at} className="w-[72px] shrink-0 text-right font-mono text-xs text-muted-foreground">
        {formatRelative(report.created_at)}
      </time>
    </li>
  )
}

interface ReportsPageProps {
  readonly agentId: number
  readonly index: number
  readonly isLast: boolean
  readonly onMore: () => void
  readonly onOpen: (id: string) => void
}

/** One page of reports, as list items of the section's one list. */
function ReportsPage({ agentId, index, isLast, onMore, onOpen }: ReportsPageProps) {
  const filters = reportsPageFilters(index)
  const { data, error, isLoading, refetch } = useAgentReports(agentId, filters)
  if (error) {
    return <li className={ROW}><div className="flex-1"><SectionFailed message={REPORTS_FAILED} error={error} onRetry={() => void refetch()} /></div></li>
  }
  if (isLoading || !data) return <li className={ROW}><SectionLoading /></li>
  const reports = data.reports ?? []
  return (
    <>
      {reports.map((report) => <ReportRow key={report.id} report={report} onOpen={onOpen} />)}
      {isLast && hasMoreAfter(filters.offset, reports.length, data.total ?? 0) && (
        <li className={ROW}><ShowMore onClick={onMore} /></li>
      )}
    </>
  )
}

/** `pages` is the tab's, so the reports shown survive a move to another tab. */
export function ReportsSection({ agentId, pages, onMore }: { agentId: number; pages: number; onMore: () => void }) {
  const [openId, setOpenId] = useState<string | null>(null)
  const { data, error, isLoading, refetch } = useAgentReports(agentId, reportsPageFilters(0))
  const latest = data?.reports ?? []
  const indexes = pageIndexes(pages)

  let body: ReactNode
  if (error) body = <SectionFailed message={REPORTS_FAILED} error={error} onRetry={() => void refetch()} />
  else if (isLoading || !data) body = <SectionLoading />
  else if (latest.length === 0) body = <EmptyLine>{REPORTS_EMPTY}</EmptyLine>
  else body = (
    <>
      <StatGrid stats={summaryStats(summarizeReports(latest, data.total ?? latest.length))} />
      <ul className="m-0 list-none overflow-hidden rounded-lg border border-border bg-card p-0">
        {indexes.map((index) => (
          <ReportsPage key={index} agentId={agentId} index={index} isLast={index === indexes.length - 1} onMore={onMore} onOpen={setOpenId} />
        ))}
      </ul>
    </>
  )

  return (
    <ActivitySection id="reports" heading={REPORTS_HEADING} caption={reportsCaption(REPORTS_PAGE_SIZE)}>
      {body}
      <ReportViewer reportId={openId} onClose={() => setOpenId(null)} />
    </ActivitySection>
  )
}

/**
 * PRD-290 §4.3 (US-104) — the Reports section, moved from the old Details popup's Reports tab
 * (`GET /api/reports/agent/{id}?period=30d`): the total, how many read OK and how many need attention, the
 * average grade (out of 5) and how many are ungraded, then the reports themselves, newest first.
 */
import type { AgentReport } from '@/hooks/use-reports-api'

/** Reports asked for per page (the popup listed 10); "Show more" asks for one more page. */
export const REPORTS_PAGE_SIZE = 10
export const REPORTS_PERIOD = '30d'

export interface ReportsPageFilters {
  readonly period: string
  readonly limit: number
  readonly offset: number
}

/** The read of one page; the summary and the first page share it, so they make one request. */
export function reportsPageFilters(index: number): ReportsPageFilters {
  return { period: REPORTS_PERIOD, limit: REPORTS_PAGE_SIZE, offset: index * REPORTS_PAGE_SIZE }
}

const GRADE_DIGITS = 1
const ATTENTION_STATUSES: ReadonlySet<string> = new Set(['warning', 'critical'])

export const REPORT_STATUS_DOTS: Readonly<Record<string, string>> = Object.freeze({
  ok: 'bg-[hsl(var(--success))]',
  warning: 'bg-[hsl(var(--warning))]',
  critical: 'bg-destructive',
  info: 'bg-[hsl(var(--info))]',
})

export interface ReportsSummary {
  readonly total: number
  readonly ok: number
  readonly attention: number
  /** The average grade of the graded reports listed, as "4.5"; null when none is graded. */
  readonly averageGrade: string | null
  readonly ungraded: number
}

type SummaryReport = Pick<AgentReport, 'status' | 'grade'>

/** The counts over the reports listed; `total` is the read's own count over the window. */
export function summarizeReports(reports: readonly SummaryReport[], total: number): ReportsSummary {
  const grades = reports.map((report) => report.grade).filter((grade): grade is number => typeof grade === 'number' && grade > 0)
  const sum = grades.reduce((acc, grade) => acc + grade, 0)
  return {
    total,
    ok: reports.filter((report) => report.status === 'ok').length,
    attention: reports.filter((report) => ATTENTION_STATUSES.has(report.status)).length,
    averageGrade: grades.length > 0 ? (sum / grades.length).toFixed(GRADE_DIGITS) : null,
    ungraded: reports.length - grades.length,
  }
}

export function reportStatusDot(status: string): string {
  return REPORT_STATUS_DOTS[status] ?? REPORT_STATUS_DOTS.info
}

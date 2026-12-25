/**
 * What the approval queue and the upload page both draw of a plugin's security scan: its verdict, and one row per
 * finding of the static analysis or of the LLM review.
 */
import { AlertTriangle, Shield, ShieldAlert, ShieldCheck, ShieldX } from 'lucide-react'

import { Badge } from '@/components/ui/badge'

export interface ScanFinding {
  type?: string
  category?: string
  severity: string
  file?: string
  line?: number
  pattern?: string
  matched_text?: string
  description?: string
  evidence?: string
}

export interface ScanResult {
  id: string
  plugin_slug: string
  plugin_version: string
  static_scan_status: string | null
  static_findings: ScanFinding[] | null
  blocked_patterns_found: string[] | null
  llm_scan_status: string | null
  llm_risk_score: number | null
  llm_findings: ScanFinding[] | null
  llm_summary: string | null
  llm_model_used: string | null
  llm_tokens_used: number | null
  overall_verdict: string | null
  scanned_at: string | null
  scanned_by: string | null
}

export function VerdictBadge({ verdict }: { readonly verdict: string | null }) {
  switch (verdict) {
    case 'safe':
      return (
        <Badge className="bg-success/10 text-success border-success/20">
          <ShieldCheck className="h-3 w-3 mr-1" />
          Safe
        </Badge>
      )
    case 'review_required':
      return (
        <Badge className="bg-warning/10 text-warning border-warning/20">
          <ShieldAlert className="h-3 w-3 mr-1" />
          Review Required
        </Badge>
      )
    case 'blocked':
      return (
        <Badge className="bg-destructive/20 text-destructive border-destructive/30">
          <ShieldX className="h-3 w-3 mr-1" />
          Blocked
        </Badge>
      )
    default:
      return (
        <Badge className="bg-secondary/50 text-muted-foreground border-border/30">
          <Shield className="h-3 w-3 mr-1" />
          Pending
        </Badge>
      )
  }
}

function severityColor(severity: string) {
  switch (severity) {
    case 'critical':
      return 'text-destructive'
    case 'high':
      return 'text-primary'
    case 'medium':
      return 'text-warning'
    case 'low':
      return 'text-info'
    default:
      return 'text-muted-foreground'
  }
}

const PLACE_CLASS = 'text-xs text-muted-foreground mt-1 font-mono'

interface FindingRowProps {
  readonly finding: ScanFinding
  readonly label: string | undefined
  /** The file it is in, with the line where one is known. */
  readonly place: string | undefined
  /** The text the finding rests on, named. */
  readonly proof: string | null
}

function FindingRow({ finding, label, place, proof }: FindingRowProps) {
  const color = severityColor(finding.severity)
  return (
    <div className="p-2 rounded bg-secondary/50 border border-secondary text-sm">
      <div className="flex items-center gap-2 mb-1">
        <AlertTriangle className={`h-3 w-3 ${color}`} />
        <span className={`font-medium ${color}`}>{finding.severity}</span>
        <span className="text-muted-foreground">|</span>
        <span className="text-foreground/90">{label}</span>
      </div>
      <p className="text-foreground/90">{finding.description}</p>
      {place && <p className={PLACE_CLASS}>{place}</p>}
      {proof && <p className={`${PLACE_CLASS} truncate`}>{proof}</p>}
    </div>
  )
}

/** A finding of the static analysis: its place has a line, and it shows the text that matched. */
export function StaticFindingRow({ finding }: { readonly finding: ScanFinding }) {
  return (
    <FindingRow
      finding={finding}
      label={finding.type || finding.category}
      place={finding.file && finding.line ? `${finding.file}:${finding.line}` : finding.file}
      proof={finding.matched_text ? `Match: ${finding.matched_text}` : null}
    />
  )
}

/** A finding of the LLM review: it names a file, and gives its evidence. */
export function LlmFindingRow({ finding }: { readonly finding: ScanFinding }) {
  return (
    <FindingRow
      finding={finding}
      label={finding.category || finding.type}
      place={finding.file}
      proof={finding.evidence ? `Evidence: ${finding.evidence}` : null}
    />
  )
}

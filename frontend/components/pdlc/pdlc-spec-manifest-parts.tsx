'use client'

import { StatusBadge, type StatusVariant } from '@/components/shared'
import type {
  PdlcChangeProofSpec,
  PdlcContextManifest,
  PdlcContextManifestEntry,
  PdlcTraceabilityRow,
} from '@/lib/api/pdlc-specs'

const TIER_LABELS: Record<string, string> = {
  spec_slice: 'Spec slice',
  touched_files: 'Touched files',
  neighbors_1hop: '1-hop neighbors',
  path_matched_standards: 'Repo standards',
  compound_learnings: 'Compound learnings',
}

function riskVariant(tier: string): StatusVariant {
  if (tier === 'sensitive') return 'error'
  if (tier === 'standard') return 'warning'
  if (tier === 'routine') return 'info'
  return 'neutral'
}

function statusBadgeVariant(status: string | null | undefined): StatusVariant {
  const s = (status || '').toLowerCase()
  if (s === 'passed' || s === 'verified' || s === 'clean' || s === 'ok') return 'success'
  if (s === 'failed' || s === 'blocked' || s === 'violated' || s === 'missing') return 'error'
  if (s === 'warning' || s === 'findings' || s === 'unverified') return 'warning'
  return 'neutral'
}

function buildTraceRows(spec: PdlcChangeProofSpec): readonly PdlcTraceabilityRow[] {
  const explicit = spec.traceability?.matrix ?? spec.traceability?.rows
  if (explicit && explicit.length > 0) return explicit
  const reqs = spec.requirements ?? []
  const acs = spec.acceptance_criteria ?? []
  const rows: PdlcTraceabilityRow[] = []
  for (const req of reqs) {
    const linked = acs.filter((ac) => {
      if (Array.isArray(ac.req_ids)) return ac.req_ids.includes(req.id)
      const single = (ac as { req_id?: unknown }).req_id
      return typeof single === 'string' && single === req.id
    })
    if (linked.length === 0) {
      rows.push({ req_id: req.id, ac_id: null, statement: req.statement, verifier_status: 'missing' })
    } else {
      for (const ac of linked) {
        rows.push({ req_id: req.id, ac_id: ac.id, statement: ac.statement, verifier_status: ac.status })
      }
    }
  }
  return rows
}

/** Living Spec header + REQ-XX → AC-XX → verifier/review traceability matrix. */
export function LivingSpecSection({ spec }: { spec: PdlcChangeProofSpec }) {
  const rows = buildTraceRows(spec)
  const specLabel = spec.spec_id ?? spec.deliverable_id ?? 'Spec'
  const ceremonyTier = spec.ceremony_tier?.trim() || ''
  const riskTier = spec.risk_tier?.trim() || ''
  const metaParts: string[] = []
  if (spec.version != null) metaParts.push(`v${spec.version}`)
  if (spec.digest_sha256) metaParts.push(`sha256:${spec.digest_sha256.slice(0, 12)}`)
  if (spec.l0_bypass) metaParts.push('L0 micro-fix bypass')

  return (
    <div data-testid="pdlc-living-spec-section" className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="space-y-0.5">
          <h3 className="text-sm font-semibold text-foreground">
            Living Spec <span className="font-mono">{specLabel}</span>
          </h3>
          {metaParts.length > 0 && (
            <p className="text-xs font-mono text-muted-foreground">{metaParts.join(' · ')}</p>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {ceremonyTier && (
            <StatusBadge status={ceremonyTier === 'L2' ? 'warning' : 'info'}>{ceremonyTier}</StatusBadge>
          )}
          {riskTier && <StatusBadge status={riskVariant(riskTier)}>{riskTier}</StatusBadge>}
          {spec.digest_valid === false && <StatusBadge status="error">Digest mismatch</StatusBadge>}
        </div>
      </div>

      {spec.traceability?.ok === false && (
        <p role="alert" className="rounded-lg border border-destructive/30 bg-destructive/10 p-2.5 text-xs text-destructive">
          Traceability check failed: resolve orphan or dangling REQ/AC entries before merge.
        </p>
      )}

      {rows.length === 0 ? (
        <p className="text-xs text-muted-foreground">No requirements or acceptance criteria recorded.</p>
      ) : (
        <div className="overflow-x-auto rounded-lg border border-border">
          <table className="w-full text-left text-xs">
            <thead className="bg-muted/50 text-muted-foreground">
              <tr>
                <th className="px-3 py-2 font-medium">REQ</th>
                <th className="px-3 py-2 font-medium">AC</th>
                <th className="px-3 py-2 font-medium">Verifier</th>
                <th className="px-3 py-2 font-medium">Review</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border">
              {rows.map((row, idx) => (
                <tr key={`${row.req_id}-${row.ac_id ?? 'none'}-${idx}`} className="bg-card">
                  <td className="px-3 py-2 font-mono text-foreground">{row.req_id}</td>
                  <td className="px-3 py-2 font-mono text-foreground">{row.ac_id ?? '—'}</td>
                  <td className="px-3 py-2">
                    <StatusBadge status={statusBadgeVariant(row.verifier_status)}>
                      {row.verifier_status ?? 'pending'}
                    </StatusBadge>
                  </td>
                  <td className="px-3 py-2">
                    <StatusBadge status={statusBadgeVariant(row.review_status)}>
                      {row.review_status ?? 'pending'}
                    </StatusBadge>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

function ManifestEntriesTable({
  included,
  truncated,
  excluded,
}: {
  included: readonly PdlcContextManifestEntry[]
  truncated: readonly PdlcContextManifestEntry[]
  excluded: readonly PdlcContextManifestEntry[]
}) {
  const combined = [
    ...included.map((e) => ({ bucket: 'included', entry: e })),
    ...truncated.map((e) => ({ bucket: 'truncated', entry: e })),
    ...excluded.map((e) => ({ bucket: 'excluded', entry: e })),
  ]
  if (combined.length === 0) return null
  return (
    <details className="rounded-lg border border-border bg-background p-2.5">
      <summary className="cursor-pointer text-xs font-medium text-foreground">
        {`Manifest items (${combined.length})`}
      </summary>
      <div className="mt-2 overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead className="text-muted-foreground">
            <tr>
              <th className="py-1 pr-3 font-medium">Bucket</th>
              <th className="py-1 pr-3 font-medium">Tier</th>
              <th className="py-1 pr-3 font-medium">Path / ID</th>
              <th className="py-1 font-medium">Tokens</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-border">
            {combined.map(({ bucket, entry }, idx) => {
              const rawTokens = entry.tokens ?? entry.kept_tokens ?? entry.original_tokens
              const tokenText =
                typeof rawTokens === 'number' && Number.isFinite(rawTokens)
                  ? rawTokens.toLocaleString()
                  : '—'
              return (
                <tr key={`${bucket}-${entry.item_id ?? entry.id ?? entry.path ?? idx}`}>
                  <td className="py-1 pr-3 text-muted-foreground">{bucket}</td>
                  <td className="py-1 pr-3 text-muted-foreground">
                    {entry.tier ? (TIER_LABELS[entry.tier] ?? entry.tier) : '—'}
                  </td>
                  <td className="py-1 pr-3 font-mono text-foreground">{entry.path ?? entry.item_id ?? entry.id ?? '—'}</td>
                  <td className="py-1 font-mono text-foreground">{tokenText}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </details>
  )
}

function ContextManifestCard({ manifest }: { manifest: PdlcContextManifest }) {
  const stepLabel = manifest.step_id || 'preview'
  const totalTokens = Number(manifest.total_tokens ?? 0)
  const tokenBudget = Number(manifest.token_budget ?? 0)
  const ratio = tokenBudget > 0 ? Math.min(100, Math.round((totalTokens / tokenBudget) * 100)) : 0
  const barTone = ratio >= 100 ? 'bg-destructive' : ratio >= 85 ? 'bg-warning' : 'bg-primary'
  const shaPrefix = manifest.packet_sha256 ? manifest.packet_sha256.slice(0, 12) : '—'
  const includedCount = manifest.included_count ?? manifest.included?.length ?? 0
  const truncatedCount = manifest.truncated_count ?? manifest.truncated?.length ?? 0
  const excludedCount = manifest.excluded_count ?? manifest.excluded?.length ?? 0
  const tiers = Object.entries(manifest.budget_by_tier ?? {})

  return (
    <div data-testid={`pdlc-context-manifest-${stepLabel}`} className="rounded-lg border border-border bg-background/60 p-3.5 space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <span className="font-mono font-semibold text-foreground">{stepLabel}</span>
        <span className="font-mono text-muted-foreground">
          sha256:{shaPrefix} · {totalTokens.toLocaleString()} / {tokenBudget.toLocaleString()} tok
        </span>
      </div>

      <div className="h-2 w-full overflow-hidden rounded-full bg-muted" role="progressbar" aria-valuenow={ratio} aria-valuemin={0} aria-valuemax={100} aria-label={`${stepLabel} token budget usage`}>
        <div className={`h-full transition-all ${barTone}`} style={{ width: `${ratio}%` }} />
      </div>

      <div className="flex flex-wrap gap-2 text-[11px] text-muted-foreground">
        <span>{includedCount} included</span>
        <span>·</span>
        <span>{truncatedCount} truncated</span>
        <span>·</span>
        <span>{excludedCount} excluded</span>
      </div>

      {tiers.length > 0 && (
        <dl className="grid grid-cols-2 gap-x-4 gap-y-1 text-xs sm:grid-cols-3">
          {tiers.map(([tier, tokens]) => (
            <div key={tier} className="flex items-center justify-between gap-2 rounded border border-border/60 bg-card px-2 py-1">
              <dt className="truncate text-muted-foreground">{TIER_LABELS[tier] ?? tier}</dt>
              <dd className="font-mono text-foreground">{Number(tokens ?? 0).toLocaleString()}</dd>
            </div>
          ))}
        </dl>
      )}

      <ManifestEntriesTable
        included={manifest.included ?? []}
        truncated={manifest.truncated ?? []}
        excluded={manifest.excluded ?? []}
      />
    </div>
  )
}

/** Progressive-Disclosure Context Manifest summary list. */
export function ContextManifestSection({ manifests }: { manifests: readonly PdlcContextManifest[] }) {
  return (
    <div data-testid="pdlc-context-manifests-section" className="space-y-2.5">
      <h3 className="text-sm font-semibold text-foreground">Context Manifests</h3>
      {manifests.map((manifest, idx) => (
        <ContextManifestCard key={`${manifest.step_id || 'preview'}-${manifest.packet_sha256 ?? idx}`} manifest={manifest} />
      ))}
    </div>
  )
}

'use client'

/**
 * PRD-327 Wave 2 (US-204) — Copyable DNS / CNAME records drawer for AWS Amplify custom domains.
 * Fetches `GET /api/v1/pdlc/deploy-targets/{target_id}/custom-domain` when opened.
 */
import { useEffect, useState } from 'react'
import { Check, Copy, Globe, Loader2 } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import {
  getDeployTargetCustomDomain,
  type DeployTargetCustomDomainResponse,
  type DeployTargetDnsRecord,
} from '@/lib/api/pdlc-deploy-targets'

function extractDomainError(err: unknown): string {
  if (err && typeof err === 'object') {
    const rec = err as { body?: unknown; detail?: unknown; message?: unknown }
    const detail =
      rec.body && typeof rec.body === 'object' && 'detail' in rec.body
        ? (rec.body as { detail: unknown }).detail
        : rec.detail
    if (typeof detail === 'string' && detail.trim()) return detail
    if (typeof rec.message === 'string' && rec.message.trim()) return rec.message
  }
  return 'Could not load custom domain DNS records.'
}

async function copyRecordValue(value: string): Promise<boolean> {
  try {
    if (navigator?.clipboard?.writeText) {
      await navigator.clipboard.writeText(value)
      return true
    }
  } catch {
    // Ignore clipboard rejection in restricted contexts.
  }
  return false
}

export interface PdlcCustomDomainDrawerProps {
  readonly targetId: string
  readonly customDomain: string
}

export function PdlcCustomDomainDrawer({ targetId, customDomain }: PdlcCustomDomainDrawerProps) {
  const [data, setData] = useState<DeployTargetCustomDomainResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [copiedKey, setCopiedKey] = useState<string | null>(null)

  useEffect(() => {
    let active = true
    setLoading(true)
    setError(null)
    getDeployTargetCustomDomain(targetId)
      .then((res) => {
        if (active) setData(res)
      })
      .catch((err) => {
        if (active) setError(extractDomainError(err))
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [targetId, customDomain])

  const handleCopy = async (key: string, value: string) => {
    const ok = await copyRecordValue(value)
    if (ok) {
      setCopiedKey(key)
      window.setTimeout(() => setCopiedKey((prev) => (prev === key ? null : prev)), 2000)
    }
  }

  const records: readonly DeployTargetDnsRecord[] =
    data && Array.isArray(data.records) ? data.records : []

  return (
    <div
      data-testid={`deploy-target-dns-${targetId}`}
      className="rounded-lg border border-border bg-muted/25 p-3 space-y-2.5 text-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 font-medium text-foreground">
          <Globe className="h-3.5 w-3.5 text-muted-foreground" aria-hidden="true" />
          <span>Custom Domain DNS Records</span>
          <span className="font-mono text-muted-foreground">({data?.domain_name || customDomain})</span>
        </div>
        {data?.domain_status && (
          <Badge variant="outline" className="font-mono text-[11px]">
            {data.domain_status}
          </Badge>
        )}
      </div>

      {loading ? (
        <p className="inline-flex items-center gap-1.5 text-muted-foreground">
          <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
          Loading DNS records…
        </p>
      ) : error ? (
        <p role="alert" className="text-destructive">{error}</p>
      ) : records.length === 0 ? (
        <p className="text-muted-foreground">No DNS records returned for this domain yet.</p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-[11px]">
            <thead>
              <tr className="border-b border-border text-muted-foreground">
                <th className="py-1.5 pr-3 font-medium">Type</th>
                <th className="py-1.5 pr-3 font-medium">Name</th>
                <th className="py-1.5 pr-3 font-medium">Target</th>
                <th className="py-1.5 pr-3 font-medium">Purpose</th>
                <th className="py-1.5 font-medium text-right">Copy</th>
              </tr>
            </thead>
            <tbody>
              {records.map((rec, idx) => {
                const rowKey = `${rec.type}-${rec.name}-${idx}`
                const copied = copiedKey === rowKey
                return (
                  <tr key={rowKey} className="border-b border-border/50 last:border-b-0">
                    <td className="py-1.5 pr-3 font-mono font-semibold">{rec.type}</td>
                    <td className="py-1.5 pr-3 font-mono break-all">{rec.name}</td>
                    <td className="py-1.5 pr-3 font-mono break-all">{rec.target}</td>
                    <td className="py-1.5 pr-3 text-muted-foreground">
                      {rec.purpose.replace(/_/g, ' ')}
                    </td>
                    <td className="py-1.5 text-right">
                      <Button
                        type="button"
                        size="sm"
                        variant="ghost"
                        aria-label={`Copy ${rec.type} target for ${rec.name}`}
                        onClick={() => void handleCopy(rowKey, rec.target)}
                        className="h-6 px-2 text-[11px]"
                      >
                        {copied ? (
                          <><Check className="mr-1 h-3 w-3" aria-hidden="true" />Copied</>
                        ) : (
                          <><Copy className="mr-1 h-3 w-3" aria-hidden="true" />Copy</>
                        )}
                      </Button>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

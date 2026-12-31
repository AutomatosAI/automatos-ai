'use client'

/**
 * PRD-327 Wave 2 (US-204) — AWS Amplify Hosting CloudFormation Quick-Create & Local CLI helper.
 *
 * Fetches workspace ExternalId and stack launch metadata from
 * `GET /api/v1/pdlc/deploy-targets/aws-amplify/setup-meta`. Degrades cleanly when unavailable.
 */
import { useEffect, useState } from 'react'
import { Check, Copy, Download, ExternalLink, Info, Terminal } from 'lucide-react'
import { Button } from '@/components/ui/button'
import {
  downloadAwsAmplifyCfnTemplate,
  getAwsAmplifySetupMeta,
  type AwsAmplifySetupMetaResponse,
} from '@/lib/api/pdlc-deploy-targets'

const REGIONAL_AWS_CONSOLE_RE = /^[a-z]{2}-[a-z-]+-\d\.console\.aws\.amazon\.com$/

function safeAwsConsoleUrl(raw: string | null | undefined): string | null {
  const cleaned = (raw || '').trim()
  if (!cleaned) return null
  try {
    const parsed = new URL(cleaned)
    const isConsoleHost =
      parsed.hostname === 'console.aws.amazon.com' || REGIONAL_AWS_CONSOLE_RE.test(parsed.hostname)
    const isConsole = parsed.protocol === 'https:' && isConsoleHost
    const isAllowedPath =
      parsed.pathname.startsWith('/cloudformation/') || parsed.pathname.startsWith('/amplify/')
    if (isConsole && isAllowedPath && !parsed.username && !parsed.password && !parsed.port) {
      return cleaned
    }
    return null
  } catch {
    return null
  }
}

function safeDownloadUrl(raw: string | null | undefined): string | null {
  const cleaned = (raw || '').trim()
  if (!cleaned) return null
  if (cleaned.startsWith('/') && !cleaned.startsWith('//')) return cleaned
  try {
    const parsed = new URL(cleaned)
    return parsed.protocol === 'https:' ? cleaned : null
  } catch {
    return null
  }
}

async function copyText(value: string): Promise<boolean> {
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

async function triggerTemplateDownload(downloadUrl: string): Promise<void> {
  const blob = await downloadAwsAmplifyCfnTemplate(downloadUrl)
  const objectUrl = URL.createObjectURL(blob)
  try {
    const anchor = document.createElement('a')
    anchor.href = objectUrl
    anchor.download = 'automatos-amplify-deploy-target.yaml'
    anchor.click()
  } finally {
    URL.revokeObjectURL(objectUrl)
  }
}

function LocalStackFallback({
  downloadUrl,
  cliCommand,
  copiedCli,
  onCopyCli,
}: {
  readonly downloadUrl: string | null
  readonly cliCommand: string
  readonly copiedCli: boolean
  readonly onCopyCli: () => void
}) {
  const [downloading, setDownloading] = useState(false)
  const handleDownload = async () => {
    if (!downloadUrl || downloading) return
    setDownloading(true)
    try {
      await triggerTemplateDownload(downloadUrl)
    } catch {
      // Ignore network cancellation; user can retry or copy CLI command.
    } finally {
      setDownloading(false)
    }
  }
  return (
    <div data-testid="aws-amplify-local-fallback" className="space-y-2">
      {downloadUrl && (
        <Button
          type="button"
          variant="outline"
          size="sm"
          className="w-full"
          disabled={downloading}
          data-testid="aws-amplify-download-yaml"
          onClick={handleDownload}
        >
          <Download className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
          {downloading ? 'Downloading CloudFormation YAML...' : 'Download CloudFormation YAML'}
        </Button>
      )}
      {cliCommand && (
        <div className="space-y-1">
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1 text-[11px] font-medium text-foreground">
              <Terminal className="h-3 w-3" aria-hidden="true" />
              Deploy via AWS CLI
            </span>
            <Button
              type="button"
              variant="ghost"
              size="sm"
              aria-label="Copy AWS CLI deploy command"
              data-testid="aws-amplify-copy-cli"
              onClick={onCopyCli}
              className="h-6 px-2 text-[11px]"
            >
              {copiedCli ? (
                <><Check className="mr-1 h-3 w-3" aria-hidden="true" />Copied</>
              ) : (
                <><Copy className="mr-1 h-3 w-3" aria-hidden="true" />Copy</>
              )}
            </Button>
          </div>
          <pre
            data-testid="aws-amplify-cli-command"
            className="overflow-x-auto rounded-md border border-border bg-background p-2 font-mono text-[11px] text-foreground"
          >
            {cliCommand}
          </pre>
        </div>
      )}
    </div>
  )
}

export function AwsAmplifySetupSection() {
  const [meta, setMeta] = useState<AwsAmplifySetupMetaResponse | null>(null)
  const [copiedField, setCopiedField] = useState<'external_id' | 'cli' | null>(null)

  useEffect(() => {
    let active = true
    getAwsAmplifySetupMeta()
      .then((res) => {
        if (active && res && typeof res === 'object' && typeof res.external_id === 'string') {
          setMeta(res)
        }
      })
      .catch(() => {
        // Degrade cleanly if setup-meta endpoint is unavailable.
      })
    return () => {
      active = false
    }
  }, [])

  if (!meta) return null

  const quickCreateUrl = meta.quick_create_available ? safeAwsConsoleUrl(meta.quick_create_url) : null
  const downloadUrl = safeDownloadUrl(meta.template_download_url)
  const defaultRegion = meta.default_region || 'eu-north-1'
  const regions =
    Array.isArray(meta.recommended_regions) && meta.recommended_regions.length > 0
      ? meta.recommended_regions.join(', ')
      : defaultRegion

  const handleCopy = async (field: 'external_id' | 'cli', text: string) => {
    const ok = await copyText(text)
    if (ok) {
      setCopiedField(field)
      window.setTimeout(() => setCopiedField((prev) => (prev === field ? null : prev)), 2000)
    }
  }

  return (
    <div
      data-testid="aws-amplify-setup-section"
      className="rounded-lg border border-border bg-muted/30 p-3 space-y-2.5 text-xs"
    >
      <div className="space-y-1">
        <span className="text-[11px] font-medium text-foreground">Workspace External ID</span>
        <div className="flex items-center justify-between gap-2 rounded-md border border-border bg-background px-2.5 py-1.5">
          <code data-testid="aws-amplify-external-id" className="truncate font-mono text-[11px]">
            {meta.external_id}
          </code>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            aria-label="Copy External ID"
            data-testid="aws-amplify-copy-external-id"
            onClick={() => void handleCopy('external_id', meta.external_id)}
            className="h-6 px-2 text-[11px] shrink-0"
          >
            {copiedField === 'external_id' ? (
              <><Check className="mr-1 h-3 w-3" aria-hidden="true" />Copied</>
            ) : (
              <><Copy className="mr-1 h-3 w-3" aria-hidden="true" />Copy</>
            )}
          </Button>
        </div>
      </div>

      {quickCreateUrl ? (
        <div className="space-y-1.5">
          <Button asChild size="sm" className="w-full" data-testid="aws-amplify-quick-create-btn">
            <a href={quickCreateUrl} target="_blank" rel="noopener noreferrer">
              <ExternalLink className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
              Launch CloudFormation Stack in AWS
            </a>
          </Button>
          <p className="text-[11px] text-muted-foreground">
            Creates your Amplify App, <code className="font-mono">preview</code>/
            <code className="font-mono">main</code> branches, and a least-privilege IAM Role scoped
            to that App ARN in one click.
          </p>
        </div>
      ) : (
        <LocalStackFallback
          downloadUrl={downloadUrl}
          cliCommand={meta.cli_deploy_command}
          copiedCli={copiedField === 'cli'}
          onCopyCli={() => void handleCopy('cli', meta.cli_deploy_command)}
        />
      )}

      <div className="flex items-start gap-2 rounded-md border border-border/60 bg-background/60 p-2 text-[11px] text-muted-foreground">
        <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-primary" aria-hidden="true" />
        <div className="space-y-1">
          <p>
            <strong className="text-foreground">Region:</strong> Pick a region allowed by your AWS
            Organizations SCP (e.g. <code className="font-mono">{defaultRegion}</code>;
            recommended: <code className="font-mono">{regions}</code>).
          </p>
          <p>
            <strong className="text-foreground">Auth modes:</strong> Use{' '}
            <strong className="text-foreground">Cross-Account IAM Role (Recommended)</strong> with{' '}
            <code className="font-mono">role_arn</code>, or{' '}
            <strong className="text-foreground">Scoped IAM Access Keys (Local fallback)</strong> with{' '}
            <code className="font-mono">access_key_id</code> +{' '}
            <code className="font-mono">secret_access_key</code>.
          </p>
        </div>
      </div>
    </div>
  )
}

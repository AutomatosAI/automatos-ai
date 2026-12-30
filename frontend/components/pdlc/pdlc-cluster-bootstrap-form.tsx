'use client'

/**
 * PRD-326 Wave 2B (US-206) — "Connect Private Cluster" bootstrap form & one-time Helm snippet.
 * Keeps the single-use bootstrap token strictly in ephemeral React state (never localStorage).
 */
import { useState, type FormEvent } from 'react'
import { Check, Copy, ShieldAlert } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import {
  createPdlcClusterBootstrapToken,
  type CreateClusterBootstrapTokenResponse,
  type PdlcClusterAgentRecord,
} from '@/lib/api/pdlc-clusters'

function parseCsvList(raw: string): string[] {
  const seen = new Set<string>()
  const out: string[] = []
  for (const part of raw.split(',')) {
    const trimmed = part.trim()
    if (trimmed && !seen.has(trimmed)) {
      seen.add(trimmed)
      out.push(trimmed)
    }
  }
  return out
}

export function extractClusterError(err: unknown, fallback: string): string {
  if (err && typeof err === 'object') {
    const rec = err as { body?: unknown; detail?: unknown; message?: unknown }
    const detail =
      rec.body && typeof rec.body === 'object' && 'detail' in rec.body
        ? (rec.body as { detail: unknown }).detail
        : rec.detail
    if (typeof detail === 'string' && detail.trim()) return detail
    if (detail && typeof detail === 'object' && 'message' in detail) {
      const msg = (detail as { message: unknown }).message
      if (typeof msg === 'string' && msg.trim()) return msg
    }
    if (typeof rec.message === 'string' && rec.message.trim()) return rec.message
  }
  return fallback
}

function BootstrapHelmSnippet({
  issued,
  copied,
  onCopy,
}: {
  readonly issued: CreateClusterBootstrapTokenResponse
  readonly copied: boolean
  readonly onCopy: () => void
}) {
  return (
    <div
      data-testid="pdlc-cluster-helm-snippet"
      className="rounded-lg border border-warning/40 bg-warning/10 p-3 space-y-2"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex items-start gap-2 text-foreground">
          <ShieldAlert className="h-4 w-4 text-warning shrink-0 mt-0.5" aria-hidden="true" />
          <p>
            <strong>One-time bootstrap token:</strong> single-use and expires in 15 minutes
            {issued.expires_at ? ` (${issued.expires_at})` : ''}. It is never saved to localStorage
            or displayed again.
          </p>
        </div>
        <Button type="button" size="sm" variant="outline" onClick={onCopy}>
          {copied ? <Check className="h-3.5 w-3.5 mr-1" aria-hidden="true" /> : <Copy className="h-3.5 w-3.5 mr-1" aria-hidden="true" />}
          {copied ? 'Copied' : 'Copy command'}
        </Button>
      </div>
      <pre className="overflow-x-auto rounded-md border border-border bg-muted/40 p-2.5 font-mono text-[11px] text-foreground whitespace-pre-wrap break-all">
        <code>{issued.helm_install_command}</code>
      </pre>
    </div>
  )
}

export interface PdlcClusterBootstrapFormProps {
  readonly onCreated: (cluster: PdlcClusterAgentRecord) => void
  readonly onCancel: () => void
}

export function PdlcClusterBootstrapForm({ onCreated, onCancel }: PdlcClusterBootstrapFormProps) {
  const [name, setName] = useState('')
  const [clusterSlug, setClusterSlug] = useState('')
  const [namespacesInput, setNamespacesInput] = useState('')
  const [secretsInput, setSecretsInput] = useState('')
  const [sandboxNamespace, setSandboxNamespace] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const [issued, setIssued] = useState<CreateClusterBootstrapTokenResponse | null>(null)
  const [copied, setCopied] = useState(false)

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault()
    const cleanName = name.trim()
    const cleanSlug = clusterSlug.trim()
    const allowedNamespaces = parseCsvList(namespacesInput)
    const managedSecrets = parseCsvList(secretsInput)
    if (!cleanName || !cleanSlug || allowedNamespaces.length === 0 || managedSecrets.length === 0) {
      setErrorMsg('Provide cluster name, slug, at least one allowed namespace, and one managed secret name.')
      return
    }
    setSubmitting(true)
    setErrorMsg(null)
    try {
      const res = await createPdlcClusterBootstrapToken({
        name: cleanName,
        cluster_slug: cleanSlug,
        allowed_namespaces: allowedNamespaces,
        managed_secret_names: managedSecrets,
        ...(sandboxNamespace.trim() ? { sandbox_namespace: sandboxNamespace.trim() } : {}),
      })
      setIssued(res)
      setCopied(false)
      onCreated(res.cluster)
    } catch (err) {
      setErrorMsg(extractClusterError(err, 'Could not generate cluster bootstrap token.'))
    } finally {
      setSubmitting(false)
    }
  }

  const handleCopy = async () => {
    if (!issued) return
    try {
      await navigator.clipboard.writeText(issued.helm_install_command)
      setCopied(true)
    } catch {
      setErrorMsg('Could not copy command to clipboard. Copy it manually from the box below.')
    }
  }

  return (
    <div
      data-testid="pdlc-cluster-bootstrap-form"
      className="rounded-xl border border-border bg-card p-4 space-y-4 text-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-foreground">Connect Private Cluster</h3>
          <p className="text-muted-foreground">
            Generates a single-use outbound registration token and namespace-scoped Helm install command.
          </p>
        </div>
        <Button type="button" size="sm" variant="ghost" onClick={onCancel}>
          Close
        </Button>
      </div>

      <form onSubmit={(e) => void handleSubmit(e)} className="grid gap-3 sm:grid-cols-2">
        <label className="space-y-1">
          <span className="font-medium text-foreground">Cluster name</span>
          <Input
            aria-label="Cluster name"
            placeholder="Production k3s East"
            value={name}
            onChange={(e) => setName(e.target.value)}
            disabled={submitting}
          />
        </label>
        <label className="space-y-1">
          <span className="font-medium text-foreground">Cluster slug</span>
          <Input
            aria-label="Cluster slug"
            placeholder="prod-k3s-east"
            className="font-mono"
            value={clusterSlug}
            onChange={(e) => setClusterSlug(e.target.value)}
            disabled={submitting}
          />
        </label>
        <label className="space-y-1">
          <span className="font-medium text-foreground">Allowed namespaces (comma-separated)</span>
          <Input
            aria-label="Allowed namespaces"
            placeholder="acme-dev, acme-stg, acme-prod"
            className="font-mono"
            value={namespacesInput}
            onChange={(e) => setNamespacesInput(e.target.value)}
            disabled={submitting}
          />
        </label>
        <label className="space-y-1">
          <span className="font-medium text-foreground">Managed secret names (comma-separated)</span>
          <Input
            aria-label="Managed secret names"
            placeholder="automatos-managed-webhook"
            className="font-mono"
            value={secretsInput}
            onChange={(e) => setSecretsInput(e.target.value)}
            disabled={submitting}
          />
        </label>
        <label className="space-y-1 sm:col-span-2">
          <span className="font-medium text-foreground">Sandbox namespace (optional)</span>
          <Input
            aria-label="Sandbox namespace"
            placeholder="automatos-sandbox"
            className="font-mono"
            value={sandboxNamespace}
            onChange={(e) => setSandboxNamespace(e.target.value)}
            disabled={submitting}
          />
        </label>
        <div className="sm:col-span-2 flex flex-wrap items-center gap-2">
          <Button type="submit" size="sm" disabled={submitting}>
            {submitting ? 'Generating token…' : 'Generate Helm Install Command'}
          </Button>
        </div>
      </form>

      {errorMsg && <p role="alert" className="text-destructive">{errorMsg}</p>}

      {issued && (
        <BootstrapHelmSnippet issued={issued} copied={copied} onCopy={() => void handleCopy()} />
      )}
    </div>
  )
}

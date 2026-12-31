'use client'

/**
 * PRD-326 Wave 1 (US-101 / IDEA-076) — Shopify Protected Customer Data (PCD)-safe
 * guided connection picker. Presents the three sanctioned Shopify paths so merchants
 * never hit silent 403 PCD failures when automating orders or fulfilment.
 */
import { useState } from 'react'
import Link from 'next/link'
import { CheckCircle2, ExternalLink, KeyRound, ShieldCheck, Store, Webhook } from 'lucide-react'
import { toast } from 'sonner'

import { StatusBadge } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { apiClient } from '@/lib/api-client'
import { WORKFLOWS_HREF } from '@/lib/workflow-links'

export const SHOPIFY_PCD_REDACT_FIELDS = [
  'customer.email',
  'shipping_address',
  'billing_address',
  'phone',
] as const

export function isShopifyApp(appName: string): boolean {
  return appName.trim().toUpperCase() === 'SHOPIFY'
}

export interface ShopifyPcdPickerProps {
  readonly canManage?: boolean
  readonly connecting?: boolean
  readonly onQuickOAuth?: () => void
  readonly onCustomAppConnected?: (shopDomain: string) => void
}

function CustomAppForm({
  onConnected,
}: {
  readonly onConnected?: (shopDomain: string) => void
}) {
  const [shopDomain, setShopDomain] = useState('')
  const [accessToken, setAccessToken] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [connectedShop, setConnectedShop] = useState<string | null>(null)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    const cleanDomain = shopDomain.trim()
    const cleanToken = accessToken.trim()
    if (!cleanDomain || !cleanToken) {
      setError('Enter both your store domain (store.myshopify.com) and Admin API access token.')
      return
    }
    setBusy(true)
    setError(null)
    try {
      await apiClient.post('/api/shopify/custom-app-connect', {
        shop_domain: cleanDomain,
        access_token: cleanToken,
      })
      setConnectedShop(cleanDomain)
      setAccessToken('')
      toast('Shopify Custom App connected', { description: `Connected ${cleanDomain}.` })
      onConnected?.(cleanDomain)
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Could not connect Shopify Custom App.'
      setError(msg)
    } finally {
      setBusy(false)
    }
  }

  return (
    <form onSubmit={(e) => void handleSubmit(e)} className="mt-3 space-y-2.5 border-t border-border pt-3">
      <div className="grid gap-2 sm:grid-cols-2">
        <Input
          aria-label="Shopify store domain"
          placeholder="my-store.myshopify.com"
          value={shopDomain}
          onChange={(e) => setShopDomain(e.target.value)}
          disabled={busy}
        />
        <Input
          aria-label="Shopify Admin API access token"
          type="password"
          placeholder="shpat_…"
          value={accessToken}
          onChange={(e) => setAccessToken(e.target.value)}
          disabled={busy}
        />
      </div>
      {error && <p role="alert" className="text-xs text-destructive">{error}</p>}
      {connectedShop && (
        <p role="status" className="flex items-center gap-1.5 text-xs text-foreground">
          <CheckCircle2 className="h-3.5 w-3.5 text-success" />
          Connected {connectedShop} via Custom App Admin API.
        </p>
      )}
      <Button type="submit" size="sm" disabled={busy}>
        {busy ? 'Connecting…' : 'Connect Custom App'}
      </Button>
    </form>
  )
}

export function ShopifyPcdPicker({
  canManage = true,
  connecting = false,
  onQuickOAuth,
  onCustomAppConnected,
}: ShopifyPcdPickerProps) {
  const [showCustomForm, setShowCustomForm] = useState(false)

  return (
    <section
      aria-label="Shopify PCD-safe connection paths"
      data-testid="shopify-pcd-picker"
      className="space-y-3 rounded-xl border border-border bg-card p-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <ShieldCheck className="h-4 w-4 text-primary" />
          <h3 className="text-sm font-semibold text-foreground">Choose a Shopify PCD-safe connection path</h3>
        </div>
        <StatusBadge status="info">GDPR &amp; PCD guided</StatusBadge>
      </div>
      <p className="text-xs text-muted-foreground">
        Shopify restricts Orders and Customer data under Protected Customer Data (PCD). Pick the path that matches your goal:
      </p>

      <div className="space-y-2.5">
        <div data-testid="shopify-path-webhook" className="rounded-lg border border-border bg-muted/30 p-3 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-sm font-medium text-foreground">
              <Webhook className="h-4 w-4 text-primary" />
              <span>1. Order / Fulfilment Event Automation</span>
            </div>
            <StatusBadge status="success">Recommended</StatusBadge>
          </div>
          <p className="text-xs text-muted-foreground">
            Requires a <code className="font-mono text-foreground">profile: shopify_hmac</code> workflow configured with GDPR PII{' '}
            <code className="font-mono text-foreground">redact_fields</code> ({SHOPIFY_PCD_REDACT_FIELDS.join(', ')}).
          </p>
          <p className="text-xs text-muted-foreground">
            Setup: 1) Create a workflow in <strong>Workflows</strong> with <code className="font-mono text-foreground">profile: shopify_hmac</code> and all four <code className="font-mono text-foreground">redact_fields</code> above; 2) In <strong>Shopify Admin → Settings → Notifications → Webhooks</strong>, add your order/fulfilment webhook with a temporary https address on a site you control (real orders may be sent there until you change it), and copy the key shown under the list; 3) Paste that key into the workflow, turn it on, and give Shopify the address it shows.
          </p>
          <Button asChild size="sm" variant="outline">
            <Link href={WORKFLOWS_HREF}>Open Webhook Workflows</Link>
          </Button>
        </div>

        <div data-testid="shopify-path-custom-app" className="rounded-lg border border-border bg-muted/30 p-3 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-sm font-medium text-foreground">
              <KeyRound className="h-4 w-4 text-primary" />
              <span>2. Full Store Admin API (Orders + Customers + Products)</span>
            </div>
            <StatusBadge status="info">Exempt from Partner App PCD review</StatusBadge>
          </div>
          <p className="text-xs text-muted-foreground">
            Create a single-store Shopify Custom App in your Shopify Admin and paste its Admin API access token to connect via{' '}
            <code className="font-mono text-foreground">/api/shopify/custom-app-connect</code>.
          </p>
          {canManage && (
            <Button size="sm" variant="outline" onClick={() => setShowCustomForm((prev) => !prev)}>
              {showCustomForm ? 'Hide Custom App form' : 'Configure Custom App token'}
            </Button>
          )}
          {canManage && showCustomForm && (
            <CustomAppForm onConnected={onCustomAppConnected} />
          )}
        </div>

        <div data-testid="shopify-path-composio" className="rounded-lg border border-border bg-muted/30 p-3 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-sm font-medium text-foreground">
              <Store className="h-4 w-4 text-muted-foreground" />
              <span>3. Catalog-Only / Quick OAuth (Composio)</span>
            </div>
            <StatusBadge status="warning">Products &amp; Shop only — Orders require Webhooks or Custom App</StatusBadge>
          </div>
          <p className="text-xs text-muted-foreground">
            Fastest OAuth setup for product catalog and shop metadata without order/customer access.
          </p>
          {canManage && onQuickOAuth && (
            <Button size="sm" variant="outline" disabled={connecting} onClick={onQuickOAuth}>
              <ExternalLink className="mr-1.5 h-3.5 w-3.5" />
              {connecting ? 'Connecting…' : 'Continue with Quick OAuth'}
            </Button>
          )}
        </div>
      </div>
    </section>
  )
}

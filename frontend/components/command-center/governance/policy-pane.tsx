'use client'

/**
 * PolicyPane — PRD-196 S4 (P2-15, governance I.3). Steer the plane without
 * hand-writing JSON: posture (Balanced/Strict/Permissive), per-risk auto/ask
 * overrides, agents-inherit-admin, and the spend/token budget.
 *
 * Honest UI over silent placebo: the pane links the S3 policy-plane indicator
 * and says plainly that these settings take effect only when enforcement is on
 * (the plane ships default-OFF until PRD-192 flips it, and its watching stage blocks nothing).
 *
 * Saving sends the whole form, so nothing can be chosen or saved until what is saved now has been read: a form
 * still on its defaults would replace the workspace's policy with them.
 */

import { useEffect, useState } from 'react'
import { AlertTriangle } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { toast } from 'sonner'
import {
  usePolicy,
  useUpdatePolicy,
  useBudget,
  useUpdateBudget,
  useGovernanceStatus,
} from '@/hooks/use-governance'
import { policyStage, type PolicyStage } from '@/lib/command-center/policy-plane'

const POSTURES = [
  { value: 'balanced', label: 'Balanced', hint: 'Auto low-risk; ask on publish / external / destructive.' },
  { value: 'strict', label: 'Strict', hint: 'Ask on every write, external, and destructive action.' },
  { value: 'permissive', label: 'Permissive', hint: 'Ask only on destructive + over-budget.' },
]

const RISK_CLASSES = [
  { key: 'read', label: 'Read' },
  { key: 'internal_write', label: 'Internal write' },
  { key: 'publish', label: 'Publish' },
  { key: 'external_side_effect', label: 'External side-effect' },
  { key: 'destructive', label: 'Destructive' },
]

// PRD-292 §4.7: the budget's window in words; the value sent stays the API's.
const WINDOWS = [
  { value: 'day', label: 'Per day' },
  { value: 'month', label: 'Per month' },
  { value: 'all', label: 'All time' },
]

/** The stages at which these settings change nothing, as the banner says them. */
const INERT: Partial<Record<PolicyStage, string>> = { off: 'OFF', shadow: 'only WATCHING' }

type OverrideValue = '' | 'auto' | 'ask'

/** Says that what is saved now could not be read, so it cannot be changed, and offers to read it again. */
function NotRead({ what, onRetry }: { what: string; onRetry: () => void }) {
  return (
    <div role="alert" className="flex flex-wrap items-center gap-2 text-sm text-muted-foreground">
      <span>Couldn’t load the {what}.</span>
      <Button type="button" size="sm" variant="outline" onClick={onRetry}>
        Retry
      </Button>
    </div>
  )
}

export function PolicyPane() {
  const { data: policy, isError, refetch } = usePolicy()
  const { data: status } = useGovernanceStatus()
  const updatePolicy = useUpdatePolicy()

  const inert = INERT[policyStage(status) ?? 'on']

  // No posture is marked until the workspace's own is read.
  const [posture, setPosture] = useState('')
  const [inherit, setInherit] = useState(false)
  const [overrides, setOverrides] = useState<Record<string, OverrideValue>>({})

  useEffect(() => {
    if (policy) {
      setPosture(policy.posture)
      setInherit(policy.agents_inherit_admin)
      setOverrides((policy.route_overrides as Record<string, OverrideValue>) ?? {})
    }
  }, [policy])

  const savePolicy = async () => {
    const cleanOverrides: Record<string, 'auto' | 'ask'> = {}
    for (const [k, v] of Object.entries(overrides)) {
      if (v === 'auto' || v === 'ask') cleanOverrides[k] = v
    }
    try {
      await updatePolicy.mutateAsync({
        posture,
        agents_inherit_admin: inherit,
        route_overrides: cleanOverrides,
      })
      toast.success('Policy saved')
    } catch {
      toast.error('Failed to save policy')
    }
  }

  return (
    <div className="flex flex-col gap-5">
      {/* Honest banner: settings are inert until the plane is enforcing. */}
      {inert && (
        <Alert variant="warning" size="compact" role="note">
          <AlertTriangle />
          <AlertDescription className="text-xs">
            The policy plane is <strong>{inert}</strong> — these settings are saved but take effect only
            when enforcement is enabled. See the “Policy plane” tile above.
          </AlertDescription>
        </Alert>
      )}

      {!policy && isError && <NotRead what="policy" onRetry={() => void refetch()} />}
      <fieldset disabled={!policy} className="flex min-w-0 flex-col gap-5">
        {/* Posture */}
        <section className="flex flex-col gap-2">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Posture</h3>
          <div className="flex flex-col gap-1.5">
            {POSTURES.map((p) => (
              <label key={p.value} className="flex items-start gap-2 text-sm">
                <input
                  type="radio"
                  name="posture"
                  value={p.value}
                  checked={posture === p.value}
                  onChange={() => setPosture(p.value)}
                  className="mt-0.5"
                />
                <span>
                  <span className="font-medium">{p.label}</span>
                  <span className="block text-xs text-muted-foreground">{p.hint}</span>
                </span>
              </label>
            ))}
          </div>
        </section>

        {/* Per-risk overrides */}
        <section className="flex flex-col gap-2">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
            Per-risk overrides
          </h3>
          <div className="flex flex-col gap-1.5">
            {RISK_CLASSES.map((r) => (
              <div key={r.key} className="flex items-center justify-between gap-2 text-sm">
                <span>{r.label}</span>
                <select
                  aria-label={`Override for ${r.label}`}
                  value={overrides[r.key] ?? ''}
                  onChange={(e) =>
                    setOverrides({ ...overrides, [r.key]: e.target.value as OverrideValue })
                  }
                  className="rounded border border-border bg-background px-2 py-0.5 text-xs"
                >
                  <option value="">Posture default</option>
                  <option value="auto">Auto</option>
                  <option value="ask">Ask</option>
                </select>
              </div>
            ))}
          </div>
          <label className="flex items-center gap-2 text-sm mt-1">
            <input type="checkbox" checked={inherit} onChange={(e) => setInherit(e.target.checked)} />
            <span>
              Agents inherit admin from the workspace owner
              <span className="block text-xs text-muted-foreground">
                Off by default. When off, an agent takes an admin-only action only when the person it works for is an admin.
              </span>
            </span>
          </label>
          <div>
            <Button size="sm" disabled={!policy || updatePolicy.isLoading} onClick={savePolicy}>
              {updatePolicy.isLoading ? 'Saving…' : 'Save policy'}
            </Button>
          </div>
        </section>
      </fieldset>

      <BudgetSection />
    </div>
  )
}

/** The spend/token budget, saved on its own (PRD-196 S4). */
function BudgetSection() {
  const { data: budget, isError, refetch } = useBudget()
  const updateBudget = useUpdateBudget()
  const [maxCost, setMaxCost] = useState<string>('')
  const [maxTokens, setMaxTokens] = useState<string>('')
  const [budgetWindow, setBudgetWindow] = useState<string>('day')

  useEffect(() => {
    if (budget) {
      setMaxCost(budget.max_cost_usd != null ? String(budget.max_cost_usd) : '')
      setMaxTokens(budget.max_total_tokens != null ? String(budget.max_total_tokens) : '')
      setBudgetWindow(budget.window || 'day')
    }
  }, [budget])

  const saveBudget = async () => {
    const body: { max_cost_usd?: number; max_total_tokens?: number; window?: string } = {
      window: budgetWindow,
    }
    if (maxCost.trim() !== '') body.max_cost_usd = Number(maxCost)
    if (maxTokens.trim() !== '') body.max_total_tokens = Number(maxTokens)
    try {
      await updateBudget.mutateAsync(body)
      toast.success('Budget saved')
    } catch {
      toast.error('Failed to save budget')
    }
  }

  return (
    <section className="flex flex-col gap-2">
      <h3 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Budget</h3>
      {!budget && isError && <NotRead what="budget" onRetry={() => void refetch()} />}
      <fieldset disabled={!budget} className="flex min-w-0 flex-col gap-2">
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
          <label className="flex flex-col gap-1 text-xs">
            <span className="text-muted-foreground">Spend ceiling (USD)</span>
            <input
              type="number"
              min="0"
              step="0.01"
              value={maxCost}
              onChange={(e) => setMaxCost(e.target.value)}
              placeholder="no ceiling"
              className="rounded border border-border bg-background px-2 py-1"
            />
          </label>
          <label className="flex flex-col gap-1 text-xs">
            <span className="text-muted-foreground">Token ceiling</span>
            <input
              type="number"
              min="0"
              step="1"
              value={maxTokens}
              onChange={(e) => setMaxTokens(e.target.value)}
              placeholder="no ceiling"
              className="rounded border border-border bg-background px-2 py-1"
            />
          </label>
          <label className="flex flex-col gap-1 text-xs">
            <span className="text-muted-foreground">Window</span>
            <select
              value={budgetWindow}
              onChange={(e) => setBudgetWindow(e.target.value)}
              className="rounded border border-border bg-background px-2 py-1"
            >
              {WINDOWS.map((w) => (
                <option key={w.value} value={w.value}>
                  {w.label}
                </option>
              ))}
            </select>
          </label>
        </div>
        <div>
          <Button size="sm" disabled={!budget || updateBudget.isLoading} onClick={saveBudget}>
            {updateBudget.isLoading ? 'Saving…' : 'Save budget'}
          </Button>
        </div>
      </fieldset>
    </section>
  )
}

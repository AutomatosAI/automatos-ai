'use client'

import { useEffect, useState, type FormEvent } from 'react'

import { StatusBadge } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import {
  deletePdlcGithubLink,
  updatePdlcApprovalPolicy,
  updatePdlcGithubLink,
  type PdlcApprovalPolicy,
  type PdlcApprovalPolicyValue,
  type PdlcGithubLinkResponse,
} from '@/lib/api/pdlc'

const POLICY_OPTIONS: ReadonlyArray<{
  value: PdlcApprovalPolicyValue
  label: string
  description: string
}> = [
  {
    value: 'separate',
    label: 'Separate',
    description: 'Author or starter can never approve. Sensitive changes need 2 approvals.',
  },
  {
    value: 'separate_when_sensitive',
    label: 'Separate when sensitive',
    description: 'Author may approve Routine/Standard. Sensitive changes need 2 independent approvals.',
  },
  {
    value: 'flexible',
    label: 'Flexible',
    description: '1 approval on every tier. Self-approvals are allowed and marked on the record.',
  },
]

export interface PdlcSettingsPanelProps {
  policy: PdlcApprovalPolicy | null
  githubLink: PdlcGithubLinkResponse | null
  githubLinkUnavailable?: string | null
  canManage: boolean
  onPolicyChange: (next: PdlcApprovalPolicy) => void
  onGithubLinkChange: (next: PdlcGithubLinkResponse) => void
}

function readError(err: unknown, fallback: string): string {
  if (err && typeof err === 'object' && 'message' in err) {
    return String((err as { message: unknown }).message)
  }
  return fallback
}

/** Workspace approval policy selector (admin) and user's own GitHub account linking controls. */
export function PdlcSettingsPanel({
  policy,
  githubLink,
  githubLinkUnavailable = null,
  canManage,
  onPolicyChange,
  onGithubLinkChange,
}: PdlcSettingsPanelProps) {
  const [savingPolicy, setSavingPolicy] = useState(false)
  const [policyError, setPolicyError] = useState<string | null>(null)
  const [loginInput, setLoginInput] = useState(githubLink?.link?.github_login ?? '')
  const [savingLink, setSavingLink] = useState(false)
  const [linkError, setLinkError] = useState<string | null>(null)

  useEffect(() => {
    setLoginInput(githubLink?.link?.github_login ?? '')
  }, [githubLink?.link?.github_login])

  const handleSelectPolicy = async (nextValue: PdlcApprovalPolicyValue) => {
    setSavingPolicy(true)
    setPolicyError(null)
    try {
      onPolicyChange(await updatePdlcApprovalPolicy(nextValue))
    } catch (err) {
      setPolicyError(readError(err, 'Could not update approval policy.'))
    } finally {
      setSavingPolicy(false)
    }
  }

  const handleSaveGithub = async (event: FormEvent) => {
    event.preventDefault()
    if (!loginInput.trim()) return
    setSavingLink(true)
    setLinkError(null)
    try {
      const saved = await updatePdlcGithubLink(loginInput.trim())
      onGithubLinkChange(saved)
    } catch (err) {
      setLinkError(readError(err, 'Could not link GitHub account.'))
    } finally {
      setSavingLink(false)
    }
  }

  const handleUnlinkGithub = async () => {
    setSavingLink(true)
    setLinkError(null)
    try {
      await deletePdlcGithubLink()
      setLoginInput('')
      onGithubLinkChange({ linked: false, link: null })
    } catch (err) {
      setLinkError(readError(err, 'Could not unlink GitHub account.'))
    } finally {
      setSavingLink(false)
    }
  }

  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <section aria-label="Approval policy" className="rounded-xl border border-border bg-card p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-base font-semibold text-foreground">Approval policy</h3>
          {policy && (
            <StatusBadge status={policy.is_default ? 'neutral' : 'info'}>
              {policy.is_default ? 'Edition default' : 'Workspace setting'}
            </StatusBadge>
          )}
        </div>
        <div className="space-y-2" role="radiogroup" aria-label="Workspace PDLC approval policy">
          {POLICY_OPTIONS.map((opt) => {
            const active = policy?.policy === opt.value
            return (
              <label
                key={opt.value}
                className="flex items-start gap-2.5 rounded-lg border border-border p-3 cursor-pointer hover:bg-accent/40"
              >
                <input
                  type="radio"
                  name="pdlc-approval-policy"
                  value={opt.value}
                  checked={active}
                  disabled={!canManage || savingPolicy}
                  onChange={() => void handleSelectPolicy(opt.value)}
                  className="mt-1"
                />
                <span className="space-y-0.5 text-sm">
                  <span className="block font-medium text-foreground">{opt.label}</span>
                  <span className="block text-xs text-muted-foreground">{opt.description}</span>
                </span>
              </label>
            )
          })}
        </div>
        {!canManage && (
          <p className="text-xs text-muted-foreground">Only a workspace admin can change the approval policy.</p>
        )}
        {policyError && <p role="alert" className="text-sm text-destructive">{policyError}</p>}
      </section>

      <section aria-label="GitHub account link" className="rounded-xl border border-border bg-card p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-base font-semibold text-foreground">Your GitHub account</h3>
          <StatusBadge status={githubLinkUnavailable ? 'neutral' : githubLink?.linked ? 'success' : 'warning'}>
            {githubLinkUnavailable ? 'Unavailable' : githubLink?.linked ? `@${githubLink.link?.github_login}` : 'Not linked'}
          </StatusBadge>
        </div>
        {githubLinkUnavailable ? (
          <p data-testid="pdlc-github-link-unavailable" className="text-xs text-muted-foreground">
            {githubLinkUnavailable}
          </p>
        ) : (
          <>
            <p className="text-xs text-muted-foreground">
              Link your GitHub login so Automatos recognizes when you opened a pull request or pushed commits under Separate policy.
            </p>
            <form onSubmit={(e) => void handleSaveGithub(e)} className="flex flex-col gap-2 sm:flex-row sm:items-end">
              <div className="flex-1 space-y-1">
                <Label htmlFor="pdlc-github-login">GitHub username</Label>
                <Input
                  id="pdlc-github-login"
                  placeholder="octocat"
                  value={loginInput}
                  onChange={(e) => setLoginInput(e.target.value)}
                  disabled={savingLink}
                />
              </div>
              <Button type="submit" disabled={savingLink || !loginInput.trim()}>
                {githubLink?.linked ? 'Update link' : 'Link GitHub'}
              </Button>
              {githubLink?.linked && (
                <Button type="button" variant="outline" disabled={savingLink} onClick={() => void handleUnlinkGithub()}>
                  Unlink
                </Button>
              )}
            </form>
            {linkError && <p role="alert" className="text-sm text-destructive">{linkError}</p>}
          </>
        )}
      </section>
    </div>
  )
}

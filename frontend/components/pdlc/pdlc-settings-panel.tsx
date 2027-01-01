'use client'

import { useEffect, useState, type FormEvent } from 'react'

import { ErrorNote, type ErrorNoteText, StatusBadge } from '@/components/shared'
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
import { errorText } from '@/lib/error-text'

const POLICY_OPTIONS: ReadonlyArray<{
  value: PdlcApprovalPolicyValue
  label: string
  description: string
}> = [
  {
    value: 'separate',
    label: 'Always someone else',
    description: 'Whoever made or started a change can never approve it. A sensitive change needs two people.',
  },
  {
    value: 'separate_when_sensitive',
    label: 'Someone else when it is sensitive',
    description: 'You may approve your own everyday changes. A sensitive change needs two other people.',
  },
  {
    value: 'flexible',
    label: 'Anyone',
    description: 'One person approves, and it may be the person who made the change. The record says so when it is.',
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
  const [policyError, setPolicyError] = useState<ErrorNoteText | null>(null)
  const [loginInput, setLoginInput] = useState(githubLink?.link?.github_login ?? '')
  const [savingLink, setSavingLink] = useState(false)
  const [linkError, setLinkError] = useState<ErrorNoteText | null>(null)

  useEffect(() => {
    setLoginInput(githubLink?.link?.github_login ?? '')
  }, [githubLink?.link?.github_login])

  const handleSelectPolicy = async (nextValue: PdlcApprovalPolicyValue) => {
    setSavingPolicy(true)
    setPolicyError(null)
    try {
      onPolicyChange(await updatePdlcApprovalPolicy(nextValue))
    } catch (err) {
      setPolicyError(errorText(err, 'Could not change who has to approve.'))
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
      setLinkError(errorText(err, 'Your GitHub name was not saved.'))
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
      setLinkError(errorText(err, 'Your GitHub name was not removed.'))
    } finally {
      setSavingLink(false)
    }
  }

  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <section aria-label="Who has to approve" className="rounded-xl border border-border bg-card p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-base font-semibold text-foreground">Who has to approve</h2>
          {policy && (
            <StatusBadge status={policy.is_default ? 'neutral' : 'info'}>
              {policy.is_default ? 'As it came' : 'Set by this workspace'}
            </StatusBadge>
          )}
        </div>
        <div className="space-y-2" role="radiogroup" aria-label="Who has to approve a change">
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
        <p className="text-xs text-muted-foreground">
          A change is sensitive when, for example, it touches payments, sign-in, personal data, its own tests, how the app is built, or a
          part that your team marked. We go by the names of its files, so we can miss something. The page of a change says what we found.
        </p>
        {!canManage && (
          <p className="text-xs text-muted-foreground">Only an owner or admin can change this.</p>
        )}
        <ErrorNote error={policyError} className="text-sm" />
      </section>

      <section aria-label="Your GitHub name" className="rounded-xl border border-border bg-card p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-base font-semibold text-foreground">Your GitHub name</h2>
          <StatusBadge status={!githubLinkUnavailable && githubLink?.linked ? 'success' : 'neutral'}>
            {githubLinkUnavailable ? 'Unavailable' : githubLink?.linked ? `@${githubLink.link?.github_login}` : 'Not set'}
          </StatusBadge>
        </div>
        {githubLinkUnavailable ? (
          <p data-testid="pdlc-github-link-unavailable" className="text-xs text-muted-foreground">
            {githubLinkUnavailable}
          </p>
        ) : (
          <>
            <p className="text-xs text-muted-foreground">
              Tell Automatos your name on GitHub, so it knows which changes are yours.
            </p>
            <form onSubmit={(e) => void handleSaveGithub(e)} className="flex flex-col gap-2 sm:flex-row sm:items-end">
              <div className="flex-1 space-y-1">
                <Label htmlFor="pdlc-github-login">Your name on GitHub</Label>
                <Input
                  id="pdlc-github-login"
                  placeholder="octocat"
                  value={loginInput}
                  onChange={(e) => setLoginInput(e.target.value)}
                  disabled={savingLink}
                />
              </div>
              <Button type="submit" disabled={savingLink || !loginInput.trim()}>
                Save
              </Button>
              {githubLink?.linked && (
                <Button type="button" variant="outline" disabled={savingLink} onClick={() => void handleUnlinkGithub()}>
                  Remove
                </Button>
              )}
            </form>
            <ErrorNote error={linkError} className="text-sm" />
          </>
        )}
      </section>
    </div>
  )
}

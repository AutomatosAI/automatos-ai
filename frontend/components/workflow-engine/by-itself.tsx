'use client'

import { useEffect, useId, useState } from 'react'
import { KeyRound, Send, ShieldCheck } from 'lucide-react'

import { useCanAct } from '@/components/command-center/use-can-act'
import { CopyButton } from '@/components/settings/api-keys/copy-button'
import { DeleteConfirmation, StatusBadge } from '@/components/shared'
import { isWorkspaceManager } from '@/components/shared/page/manager-rule'
import { useWorkspaceOptional } from '@/components/workspace-provider'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'
import {
  useRotateWebhookSecret,
  useSetWebhookSecret,
  useTestWebhook,
  useTurnOff,
  useTurnOn,
} from '@/hooks/use-workflows-api'
import { apiClient } from '@/lib/api-client'
import type { ByItself, WebhookTestResponse, Workflow } from '@/types/workflows'
import { ErrorNote } from '@/components/shared'
import { failureOf, sayTime } from './say'
import { WebhookDeliveries } from './webhook-deliveries'

const SELECT_CLS = 'h-9 w-full rounded-md border border-input bg-background px-2.5 text-sm text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring'

interface SignatureProfile {
  readonly value: string
  readonly label: string
  /** Where to find the secret, where one must be given. The others get one made here when none is. */
  readonly whereSecretIs?: string
  /** True when that system shows its secret only after it has been given an address to call. */
  readonly needsAddress?: boolean
  /** What the empty box says. */
  readonly placeholder?: string
}

const SIGNATURE_PROFILES: readonly SignatureProfile[] = [
  { value: 'standard_webhooks', label: 'Standard Webhooks' },
  {
    value: 'shopify_hmac',
    label: 'Shopify HMAC',
    whereSecretIs: 'In Shopify, open Settings, Notifications, Webhooks. The key is below the list, once it has a webhook in it.',
    needsAddress: true,
  },
  {
    value: 'github_hmac',
    label: 'GitHub HMAC',
    whereSecretIs: 'Choose a long password. Enter the same one as the secret when you add the webhook in GitHub.',
    placeholder: 'Choose a password',
  },
  {
    value: 'stripe_v1',
    label: 'Stripe v1',
    whereSecretIs: "In Stripe, open Developers, Webhooks. The signing secret is on your endpoint's page.",
    needsAddress: true,
  },
  { value: 'bearer_secret', label: 'Bearer Secret' },
]
/** The server's own floor for a supplied secret (`HMAC_MIN_SECRET`, services/workflow_engine/webhook_profiles.py). */
const MIN_SUPPLIED_SECRET = 16

const profileOf = (value: string) => SIGNATURE_PROFILES.find((one) => one.value === value)
const whereSecretIs = (profile: string) => profileOf(profile)?.whereSecretIs

/** What turning a signed call on again takes. The secret of some systems comes from there, so none is made here. */
const turnedOnAgain = (profile: string) =>
  whereSecretIs(profile) === undefined
    ? 'Turning it on again gives a new address and a new secret. Give the other system both.'
    : 'Turning it on again gives a new address. Give it to the other system, and enter the secret here again.'

/** True when `secret` is one the server would take: long enough, or left out where one is made for you. */
const secretWillDo = (profile: string, secret: string) =>
  whereSecretIs(profile) === undefined || secret.trim().length >= MIN_SUPPLIED_SECRET

const GRACE_OPTIONS = [
  { value: 0, label: '0 minutes (immediate revoke)' },
  { value: 15, label: '15 minutes' },
  { value: 60, label: '60 minutes' },
  { value: 1440, label: '1440 minutes (24 hours)' },
] as const

function Copied({ label, text }: { label: string; text: string }) {
  return (
    <div className="flex items-center gap-2">
      <p className="min-w-0 flex-1 text-sm">
        <span className="block text-muted-foreground">{label}</span>
        <code className="block break-all text-foreground">{text}</code>
      </p>
      <CopyButton text={text} label={`Copy: ${label}`} />
    </div>
  )
}

function ProfilePicker({
  id,
  value,
  onChange,
  disabled,
}: {
  id: string
  value: string
  onChange: (value: string) => void
  disabled?: boolean
}) {
  return (
    <div className="space-y-1">
      <label htmlFor={id} className="block text-xs font-medium text-foreground">Signature profile</label>
      <select
        id={id}
        className={SELECT_CLS}
        value={value}
        disabled={disabled}
        onChange={(event) => onChange(event.target.value)}
      >
        {SIGNATURE_PROFILES.map((profile) => (
          <option key={profile.value} value={profile.value}>{profile.label}</option>
        ))}
      </select>
    </div>
  )
}

/** Where to find the secret, where one must be given. Nothing for the others. */
function SecretHint({ id, profile, hasAddress }: { id: string; profile: string; hasAddress: boolean }) {
  const where = whereSecretIs(profile)
  if (!where) return null
  return (
    <p id={id} className="text-xs text-muted-foreground">
      {where}
      {!hasAddress && profileOf(profile)?.needsAddress && ' It asks for an address first: give a temporary https address on a site you control, because real events may be sent there, and swap in the one you get here as soon as the workflow is on.'}
      {' '}It must be at least {MIN_SUPPLIED_SECRET} characters.
    </p>
  )
}

/** A webhook's secret. It says whether one is needed, and where to find it, before the button is pressed. */
function SecretField({
  id,
  name,
  profile,
  value,
  onChange,
  hasAddress = false,
  mustType = false,
}: {
  id: string
  name: string
  profile: string
  value: string
  onChange: (value: string) => void
  /** The workflow is on, so its address is already known. */
  hasAddress?: boolean
  /** Nothing is made here when it is left blank, whatever the profile. */
  mustType?: boolean
}) {
  const where = whereSecretIs(profile)
  const hintId = `${id}-hint`
  const required = mustType || where !== undefined
  const [shown, setShown] = useState(false)
  useEffect(() => {
    if (value === '') setShown(false)
  }, [value])
  return (
    <div className="space-y-1">
      <label htmlFor={id} className="block text-xs font-medium text-foreground">{mustType ? name : `${name} (${required ? 'required' : 'optional'})`}</label>
      <div className="flex gap-2">
        <Input
          id={id}
          type={shown ? 'text' : 'password'}
          autoComplete="off"
          required={required}
          aria-describedby={where ? hintId : undefined}
          value={value}
          onChange={(event) => onChange(event.target.value)}
          placeholder={required ? profileOf(profile)?.placeholder ?? 'Paste the signing secret' : 'Leave blank to auto-generate'}
        />
        {value !== '' && (
          <Button type="button" size="sm" variant="outline" aria-label={`${shown ? 'Hide' : 'Show'} ${name.toLowerCase()}`} onClick={() => setShown(!shown)}>
            {shown ? 'Hide' : 'Show'}
          </Button>
        )}
      </div>
      <SecretHint id={hintId} profile={profile} hasAddress={hasAddress} />
    </div>
  )
}

function RotateSecretPanel({ workflowId, profile, onRotated }: { workflowId: string; profile: string; onRotated: () => void }) {
  const rotate = useRotateWebhookSecret(workflowId)
  const [open, setOpen] = useState(false)
  const [graceMinutes, setGraceMinutes] = useState<number>(60)
  const [customSecret, setCustomSecret] = useState('')
  const [generatedSecret, setGeneratedSecret] = useState<string | null>(null)
  const graceId = useId()
  const secretId = useId()

  const handleSubmit = () => {
    const trimmed = customSecret.trim()
    setGeneratedSecret(null)
    rotate.mutate(
      { grace_minutes: graceMinutes, ...(trimmed ? { secret: trimmed } : {}) },
      {
        onSuccess: (res) => {
          setCustomSecret('')
          setGeneratedSecret(res.secret ?? null)
          onRotated()
        },
      },
    )
  }

  return (
    <div className="space-y-2 border-t border-border pt-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Button
          type="button"
          size="sm"
          variant="outline"
          aria-expanded={open}
          onClick={() => {
            if (open) {
              setCustomSecret('')
              setGeneratedSecret(null)
            }
            setOpen(!open)
          }}
        >
          <KeyRound className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
          {open ? 'Close rotation' : 'Rotate secret'}
        </Button>
      </div>
      {open && (
        <div role="region" aria-label="Rotate webhook secret" className="space-y-3 rounded-md border border-border bg-muted/20 p-3">
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="space-y-1">
              <label htmlFor={graceId} className="block text-xs font-medium text-foreground">Grace window</label>
              <select
                id={graceId}
                className={SELECT_CLS}
                value={graceMinutes}
                onChange={(event) => setGraceMinutes(Number(event.target.value))}
              >
                {GRACE_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>{opt.label}</option>
                ))}
              </select>
            </div>
            <SecretField id={secretId} name="New secret" hasAddress profile={profile} value={customSecret} onChange={setCustomSecret} />
          </div>
          <div className="flex items-center gap-2">
            <Button type="button" size="sm" disabled={rotate.isLoading || !secretWillDo(profile, customSecret)} onClick={handleSubmit}>
              {rotate.isLoading ? 'Rotating…' : 'Confirm rotate secret'}
            </Button>
          </div>
          <ErrorNote error={failureOf(rotate.error)} />
          {generatedSecret && (
            <div className="rounded-md border border-border bg-background p-2.5">
              <Copied label="New secret (copy now: it is not shown again)" text={generatedSecret} />
            </div>
          )}
          {rotate.isSuccess && !generatedSecret && (
            <p role="status" className="text-xs text-foreground">
              Secret rotated.{rotate.data.grace_expires_at ? ` Previous secret valid until ${sayTime(rotate.data.grace_expires_at)}.` : ' Previous secret revoked immediately.'}
            </p>
          )}
        </div>
      )}
    </div>
  )
}

function TestWebhookResult({ result }: { result: WebhookTestResponse }) {
  return (
    <div aria-label="Webhook test result" className="space-y-2 rounded-md border border-border bg-muted/20 p-3 text-xs">
      {result.error && <p role="alert" className="text-destructive">{result.error}</p>}
      <p className="font-medium text-foreground">{result.ok ? 'Dry-run succeeded' : 'Dry-run failed'}</p>
      <div className="grid gap-2 sm:grid-cols-2">
        <div>
          <p className="text-muted-foreground">Steps that run</p>
          <p className="font-mono text-foreground">{result.ran.length ? result.ran.join(', ') : '(none)'}</p>
        </div>
        <div>
          <p className="text-muted-foreground">Steps skipped</p>
          <p className="font-mono text-foreground">{result.skipped.length ? result.skipped.join(', ') : '(none)'}</p>
        </div>
      </div>
      <div className="space-y-1">
        <p className="text-muted-foreground">Mapped facts</p>
        <pre className="max-h-40 overflow-auto rounded-md border border-border bg-background p-2 font-mono text-[11px] text-foreground">
          {JSON.stringify(result.mapped_facts, null, 2)}
        </pre>
      </div>
      {Object.keys(result.transformed).length > 0 && (
        <div className="space-y-1">
          <p className="text-muted-foreground">Transformed outputs</p>
          <pre className="max-h-40 overflow-auto rounded-md border border-border bg-background p-2 font-mono text-[11px] text-foreground">
            {JSON.stringify(result.transformed, null, 2)}
          </pre>
        </div>
      )}
    </div>
  )
}

function TestWebhookPanel({ workflowId }: { workflowId: string }) {
  const test = useTestWebhook(workflowId)
  const [payloadText, setPayloadText] = useState('{}')
  const [headersText, setHeadersText] = useState('')
  const [inputError, setInputError] = useState<string | null>(null)
  const payloadId = useId()
  const headersId = useId()

  const handleSend = () => {
    setInputError(null)
    let payload: Record<string, unknown>
    try {
      const parsed: unknown = JSON.parse(payloadText)
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        setInputError('Payload must be a JSON object.')
        return
      }
      payload = parsed as Record<string, unknown>
    } catch (err) {
      setInputError(err instanceof Error ? `Invalid payload JSON: ${err.message}` : 'Invalid payload JSON.')
      return
    }
    let headers: Record<string, string> | undefined
    if (headersText.trim()) {
      try {
        const parsedHeaders: unknown = JSON.parse(headersText)
        if (!parsedHeaders || typeof parsedHeaders !== 'object' || Array.isArray(parsedHeaders)) {
          setInputError('Headers must be a JSON object.')
          return
        }
        headers = Object.fromEntries(
          Object.entries(parsedHeaders as Record<string, unknown>).map(([k, v]) => [k, String(v)]),
        )
      } catch (err) {
        setInputError(err instanceof Error ? `Invalid headers JSON: ${err.message}` : 'Invalid headers JSON.')
        return
      }
    }
    test.mutate({ payload, ...(headers ? { headers } : {}) })
  }

  return (
    <div className="space-y-3 rounded-lg border border-border p-3">
      <h4 className="text-sm font-medium text-foreground">Send test payload</h4>
      <div className="space-y-2">
        <div className="space-y-1">
          <label htmlFor={payloadId} className="block text-xs font-medium text-foreground">Test payload JSON</label>
          <Textarea
            id={payloadId}
            rows={4}
            value={payloadText}
            onChange={(event) => {
              setPayloadText(event.target.value)
              if (inputError) setInputError(null)
            }}
            className="font-mono text-xs"
          />
        </div>
        <div className="space-y-1">
          <label htmlFor={headersId} className="block text-xs font-medium text-foreground">Optional headers JSON</label>
          <Textarea
            id={headersId}
            rows={2}
            value={headersText}
            onChange={(event) => {
              setHeadersText(event.target.value)
              if (inputError) setInputError(null)
            }}
            placeholder='{"X-Topic": "orders/create"}'
            className="font-mono text-xs"
          />
        </div>
      </div>
      {inputError && <p role="alert" className="text-xs text-destructive">{inputError}</p>}
      <ErrorNote error={failureOf(test.error)} />
      <Button type="button" size="sm" variant="outline" disabled={test.isLoading} onClick={handleSend}>
        <Send className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
        {test.isLoading ? 'Sending…' : 'Send test payload'}
      </Button>
      {test.data && <TestWebhookResult result={test.data} />}
    </div>
  )
}

/** Gate webhook secret/test/delivery controls on workspace:manage (owner/admin), falling back to trigger flags when unmounted from WorkspaceProvider. */
function useCanManageWebhooks(itself: ByItself, canAct: boolean): boolean {
  const workspace = useWorkspaceOptional()
  if (!canAct) return false
  if (workspace != null) return isWorkspaceManager(workspace.workspace?.role)
  return itself.can_turn_on || itself.can_turn_off
}

/** What the other system needs. The secret is there only right after somebody turned it on or rotated it. */
function SignedCall({
  workflowId,
  itself,
  address,
  onceSecret,
  canManage,
  onSecretChanged,
}: {
  workflowId: string
  itself: ByItself
  address: string
  onceSecret: string | null
  canManage: boolean
  onSecretChanged: () => void
}) {
  const setSecret = useSetWebhookSecret(workflowId)
  const [profile, setProfile] = useState<string>(itself.signature_profile || 'standard_webhooks')
  const [vendorSecret, setVendorSecret] = useState('')
  const [secretSaved, setSecretSaved] = useState(false)
  const profileId = useId()
  const vendorSecretId = useId()
  const profileLabel = SIGNATURE_PROFILES.find((p) => p.value === (itself.signature_profile || 'standard_webhooks'))?.label ?? 'Standard Webhooks'

  useEffect(() => {
    setProfile(itself.signature_profile || 'standard_webhooks')
  }, [itself.signature_profile])

  const handleSaveSecret = () => {
    const trimmed = vendorSecret.trim()
    if (!trimmed) return
    setSecretSaved(false)
    setSecret.mutate(
      { secret: trimmed, signature_profile: profile },
      {
        onSuccess: () => {
          setVendorSecret('')
          setSecretSaved(true)
          onSecretChanged()
        },
      },
    )
  }

  return (
    <div className="space-y-3 rounded-lg border border-border p-3">
      <div className="flex flex-wrap items-center gap-2">
        <StatusBadge status={itself.secret_configured ? 'success' : 'warning'} size="sm">
          {itself.secret_configured ? 'Secret configured' : 'No secret configured'}
        </StatusBadge>
        <span className="inline-flex items-center gap-1 text-xs text-muted-foreground">
          <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
          {profileLabel}
        </span>
        {itself.grace_expires_at && (
          <span className="text-xs text-muted-foreground">
            Previous secret valid until {sayTime(itself.grace_expires_at)}
          </span>
        )}
      </div>
      <Copied label="The other system sends a POST to" text={`${apiClient.getBaseUrl() || window.location.origin}${address}`} />
      {onceSecret && <Copied label="It signs each call with this secret. Copy it now: it is not shown again" text={onceSecret} />}
      <p className="text-sm text-muted-foreground">
        Calls are verified using the {profileLabel} profile. Turning it off ends this address. To rotate the secret without downtime, use Rotate secret below.
      </p>
      {canManage && (
        <div className="space-y-3 border-t border-border pt-3">
          <div className="grid gap-3 sm:grid-cols-2">
            <ProfilePicker id={profileId} value={profile} onChange={setProfile} />
            <SecretField
              id={vendorSecretId}
              name="Vendor secret"
              hasAddress
              mustType
              profile={profile}
              value={vendorSecret}
              onChange={(value) => {
                setVendorSecret(value)
                if (secretSaved) setSecretSaved(false)
              }}
            />
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={!vendorSecret.trim() || !secretWillDo(profile, vendorSecret) || setSecret.isLoading}
              onClick={handleSaveSecret}
            >
              {setSecret.isLoading ? 'Saving…' : 'Save secret'}
            </Button>
            {secretSaved && <span role="status" className="text-xs text-foreground">Secret saved.</span>}
          </div>
          <ErrorNote error={failureOf(setSecret.error)} />
          <RotateSecretPanel workflowId={workflowId} profile={itself.signature_profile || 'standard_webhooks'} onRotated={onSecretChanged} />
        </div>
      )}
    </div>
  )
}

function howItStands({ on, problem, turned_on_by, turned_on_at, next }: ByItself): string {
  if (problem) return problem
  if (!on) return 'Off. It runs only when a person starts it.'
  return `On since ${sayTime(turned_on_at ?? '')}, in the name of ${turned_on_by}.${next ? ` The next time is ${sayTime(next)}.` : ''}`
}

function triggerStatus(itself: ByItself, activeLabel: string): { variant: 'error' | 'success' | 'neutral'; label: string } {
  if (itself.problem) return { variant: 'error', label: 'Error' }
  if (itself.on) return { variant: 'success', label: activeLabel }
  return { variant: 'neutral', label: 'Inactive' }
}

function EventTriggerPanel({ itself }: { itself: ByItself }) {
  const status = triggerStatus(itself, 'Subscribed')
  return (
    <div role="region" aria-label="Event trigger subscription" className="space-y-2 rounded-lg border border-border p-3 text-sm">
      <div className="flex flex-wrap items-center gap-2">
        <StatusBadge status={status.variant} size="sm">{status.label}</StatusBadge>
        <span className="text-xs font-medium text-foreground">Event subscription</span>
      </div>
      <dl className="grid gap-2 text-xs sm:grid-cols-2">
        <div>
          <dt className="text-muted-foreground">Source</dt>
          <dd className="font-mono text-foreground">{itself.source || 'Not specified'}</dd>
        </div>
        <div>
          <dt className="text-muted-foreground">Event type</dt>
          <dd className="font-mono text-foreground">{itself.event_type || 'Not specified'}</dd>
        </div>
      </dl>
    </div>
  )
}

function AlertTriggerPanel({ itself }: { itself: ByItself }) {
  const status = triggerStatus(itself, 'Listening')
  const severities = Array.from(new Set((itself.severity ?? []).filter((value) => Boolean(value))))
  return (
    <div role="region" aria-label="Alert trigger status" className="space-y-2 rounded-lg border border-border p-3 text-sm">
      <div className="flex flex-wrap items-center gap-2">
        <StatusBadge status={status.variant} size="sm">{status.label}</StatusBadge>
        <span className="text-xs font-medium text-foreground">In-cluster alert trigger</span>
      </div>
      <div className="flex flex-wrap items-center gap-1.5 text-xs">
        <span className="text-muted-foreground">Severity filter:</span>
        {severities.length > 0 ? (
          severities.map((level) => (
            <span key={level} className="rounded-full border border-border bg-muted/50 px-2 py-0.5 font-mono text-[11px] text-foreground">
              {level}
            </span>
          ))
        ) : (
          <span className="text-foreground">All severities</span>
        )}
      </div>
      {itself.source && (
        <p className="text-xs text-muted-foreground">
          Source: <span className="font-mono text-foreground">{itself.source}</span>
        </p>
      )}
    </div>
  )
}

/** Asks first when it ends an address: the next one is new. A schedule, a ticket column, an event or an alert comes back as it was. */
function TurnOffButton({ endsAddress, profile, busy, onTurnOff }: { endsAddress: boolean; profile: string; busy: boolean; onTurnOff: () => void }) {
  const [asking, setAsking] = useState(false)
  return (
    <>
      <Button variant="outline" disabled={busy} onClick={() => (endsAddress ? setAsking(true) : onTurnOff())}>{busy ? 'Turning off…' : 'Turn off'}</Button>
      <DeleteConfirmation
        open={asking}
        onOpenChange={setAsking}
        title="Turn off this address?"
        description={`Calls that the other system sends to this address stop working at once. ${turnedOnAgain(profile)}`}
        confirmLabel="Turn off"
        cancelLabel="Keep it on"
        onConfirm={onTurnOff}
        testId="turn-off-confirm"
      />
    </>
  )
}

/** PRD-320 US-402/US-403 & PRD-324 US-203/US-304: what starts it when no person does, webhook config, event/alert status. */
export function StartsByItself({ workflow, itself }: { workflow: Workflow; itself: ByItself }) {
  const canAct = useCanAct()
  const canManageWebhooks = useCanManageWebhooks(itself, canAct)
  const turnOn = useTurnOn(workflow.id)
  const turnOff = useTurnOff(workflow.id)
  const [setupProfile, setSetupProfile] = useState<string>(itself.signature_profile || 'standard_webhooks')
  const [setupSecret, setSetupSecret] = useState('')
  const setupProfileId = useId()
  const setupSecretId = useId()

  useEffect(() => {
    setSetupProfile(itself.signature_profile || 'standard_webhooks')
  }, [itself.signature_profile])

  const { last_problem: last, address, can_turn_on, can_turn_off, why_not } = itself
  const failed = turnOn.error ?? turnOff.error
  const isWebhook = itself.sort === 'webhook'
  const isEvent = itself.sort === 'event'
  const isAlert = itself.sort === 'alert'

  const handleTurnOn = () => {
    if (!isWebhook) {
      turnOn.mutate()
      return
    }
    const trimmed = setupSecret.trim()
    turnOn.mutate(
      { signature_profile: setupProfile, ...(trimmed ? { secret: trimmed } : {}) },
      { onSuccess: () => setSetupSecret('') },
    )
  }

  return (
    <section aria-label="What starts it by itself" className="space-y-3 rounded-xl border border-border bg-card p-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0 flex-1 space-y-1 text-sm">
          <h3 className="font-semibold text-foreground">{itself.says}</h3>
          <p className={itself.problem ? 'text-destructive' : 'text-foreground'}>{howItStands(itself)}</p>
          {last && !itself.problem && <p className="break-words text-destructive">It started nothing at {sayTime(last.at)}: {last.why}</p>}
          {itself.lost.map((one) => <p key={one.why} className="break-words text-destructive">{one.why} ({sayTime(one.at)})</p>)}
          {canAct && can_turn_on && itself.problem && isWebhook && <p className="text-foreground">{turnedOnAgain(setupProfile)}</p>}
          {canAct && can_turn_on && <p className="text-muted-foreground">Its runs start in your name, so somebody else has to approve what they change.</p>}
          {canAct && !can_turn_on && !can_turn_off && why_not && <p className="text-muted-foreground">{why_not}</p>}
        </div>
        {canAct && (
          <div className="flex gap-2">
            {can_turn_off && <TurnOffButton endsAddress={Boolean(address)} profile={itself.signature_profile || 'standard_webhooks'} busy={turnOff.isLoading} onTurnOff={() => turnOff.mutate(undefined, { onSuccess: turnOn.reset })} />}
            {can_turn_on && <Button disabled={turnOn.isLoading || (isWebhook && !secretWillDo(setupProfile, setupSecret))} onClick={handleTurnOn}>{turnOn.isLoading ? 'Turning on…' : 'Turn on'}</Button>}
          </div>
        )}
      </div>
      {isEvent && <EventTriggerPanel itself={itself} />}
      {isAlert && <AlertTriggerPanel itself={itself} />}
      {isWebhook && canAct && can_turn_on && !itself.on && (
        <div className="grid gap-3 rounded-lg border border-border p-3 sm:grid-cols-2">
          <ProfilePicker id={setupProfileId} value={setupProfile} onChange={setSetupProfile} />
          <SecretField id={setupSecretId} name="Vendor secret" profile={setupProfile} value={setupSecret} onChange={setSetupSecret} />
        </div>
      )}
      {address && itself.on && (
        <SignedCall
          workflowId={workflow.id}
          itself={itself}
          address={address}
          onceSecret={turnOn.data?.address === address ? turnOn.data.secret : null}
          canManage={canManageWebhooks}
          onSecretChanged={turnOn.reset}
        />
      )}
      {isWebhook && canManageWebhooks && <TestWebhookPanel workflowId={workflow.id} />}
      {isWebhook && canManageWebhooks && <WebhookDeliveries workflowId={workflow.id} retentionDays={itself.replay_retention_days} />}
      <ErrorNote error={failureOf(failed)} className="text-sm" />
    </section>
  )
}

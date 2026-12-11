/**
 * The create-key form's scopes (Settings › API keys).
 *
 * A server key is offered the scopes for a product's own backend beyond the common ones, and since PRD-299
 * US-204 the form keeps no list of them: they are the scope route's answer (`GET /api/api-keys/scopes`,
 * orchestrator/services/key_scope_choices.py), shown with the route's label and description. Each is ticked on
 * its own: Select All leaves them out, and a public key is never sent one.
 *
 * The fields run on the dialog's real `useCreateKeyForm`, given the route's answer as `useKeyScopesRead` hands it
 * over (key-scopes-fixture.ts); what would be sent is the real `buildCreatePayload`. No key is minted. The Radix
 * `<Select>` is a native `<select>` (the api-keys-step-up.test.tsx precedent), and `@clerk/nextjs` is a stub
 * because the form's module imports the step-up hook.
 */
import React from 'react'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { COMMON_PERMISSIONS, type Permission } from '@/components/settings/api-keys/api-key-types'
import { SCOPES_FAILED, SCOPES_READING } from '../copy'
import { KeyPermissionsField, KeyTypeField } from '../create-key-fields'
import { buildCreatePayload, createFormError } from '../create-key-payload'
import { useCreateKeyForm } from '../use-create-key'
import type { KeyScopesRead } from '../use-key-scopes-read'
import { SERVER_ONLY_LABELS, scopeChoices } from './key-scopes-fixture'

vi.mock('@clerk/nextjs', () => ({ useReverification: vi.fn() }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))

type WrapperProps = { children?: React.ReactNode }
vi.mock('@/components/ui/select', () => ({
  Select: ({ value, onValueChange, children }: WrapperProps & { value: string; onValueChange: (v: string) => void }) => (
    <select value={value} onChange={(e) => onValueChange(e.target.value)}>
      {children}
    </select>
  ),
  SelectTrigger: ({ children }: WrapperProps) => <>{children}</>,
  SelectValue: () => null,
  SelectContent: ({ children }: WrapperProps) => <>{children}</>,
  SelectItem: ({ value, children }: WrapperProps & { value: string }) => <option value={value}>{children}</option>,
}))

const ANSWERED: KeyScopesRead = { data: scopeChoices(), isError: false }
const COMMON_SCOPES = COMMON_PERMISSIONS.map((option) => option.value)
const NO_PERMISSION = 'Select at least one permission'

/** The key type and permissions fields, with what Create Key would send and why it would not. */
function Form({ scopes = ANSWERED }: { scopes?: KeyScopesRead }) {
  const form = useCreateKeyForm()
  const filled = { ...form, formName: 'CI', formDomains: 'example.com' }
  return (
    <>
      <KeyTypeField form={form} />
      <KeyPermissionsField form={form} scopes={scopes} />
      <output data-testid="sent">{JSON.stringify(buildCreatePayload(filled).permissions)}</output>
      <output data-testid="refusal">{createFormError(filled) ?? ''}</output>
    </>
  )
}

const sent = () => JSON.parse(screen.getByTestId('sent').textContent ?? '[]') as Permission[]
const refusal = () => screen.getByTestId('refusal').textContent
const tick = (label: string) => fireEvent.click(screen.getByLabelText(label))
const press = (name: string) => fireEvent.click(screen.getByRole('button', { name }))
const chooseKeyType = (keyType: 'public' | 'server') =>
  fireEvent.change(screen.getByRole('combobox'), { target: { value: keyType } })

afterEach(() => {
  cleanup()
})

describe('the create-key form: the server-key scopes listed', () => {
  it('lists the scopes the route answers beyond the common ones, unticked, and never mcp:connect', () => {
    render(<Form />)

    for (const label of SERVER_ONLY_LABELS) {
      expect(screen.getByLabelText(label)).toHaveAttribute('aria-checked', 'false')
    }
    expect(screen.queryByLabelText('MCP: Connect')).toBeNull()
    expect(sent()).toEqual([])
    expect(refusal()).toBe(NO_PERMISSION)
  })

  it('lists a scope the route adds, and none the route does not answer', () => {
    const answer = scopeChoices()
    const widened = {
      ...answer,
      categories: [
        ...answer.categories.filter((category) => category.category !== 'reports'),
        { category: 'notes', label: 'Notes', scopes: [{ ...answer.categories[3].scopes[0], scope: 'notes:read', label: 'Notes: Read' }] },
      ],
    }
    render(<Form scopes={{ data: widened, isError: false }} />)

    expect(screen.getByLabelText('Notes: Read')).toBeInTheDocument()
    expect(screen.queryByLabelText('Reports: Write')).toBeNull()
  })

  it('says under each one what the route says a key could do with it', () => {
    render(<Form />)

    for (const category of ANSWERED.data?.categories ?? []) {
      for (const choice of category.scopes) {
        if (!SERVER_ONLY_LABELS.includes(choice.label)) continue
        expect(screen.getByLabelText(choice.label)).toHaveAccessibleDescription(choice.description)
      }
    }
  })

  it('says so while the scopes are read, and when they could not be read', () => {
    render(<Form scopes={{ data: undefined, isError: false }} />)
    expect(screen.getByTestId('key-scopes-state')).toHaveTextContent(SCOPES_READING)
    cleanup()

    render(<Form scopes={{ data: undefined, isError: true }} />)
    expect(screen.getByRole('alert')).toHaveTextContent(SCOPES_FAILED)
    expect(screen.queryByLabelText('Tasks: Write')).toBeNull()
    expect(screen.getByLabelText('Chat')).toBeInTheDocument()
  })

})

describe('the create-key form: ticking a server-key scope', () => {
  it('sends the one that was ticked, and nothing else', () => {
    render(<Form />)

    tick('Tasks: Write')

    expect(screen.getByLabelText('Tasks: Write')).toHaveAttribute('aria-checked', 'true')
    expect(sent()).toEqual(['tasks:write'])
    expect(refusal()).toBe('')
  })

  it('Select All leaves them out', () => {
    render(<Form />)

    press('Select All')

    expect(sent()).toEqual(COMMON_SCOPES)
    for (const label of SERVER_ONLY_LABELS) {
      expect(screen.getByLabelText(label)).toHaveAttribute('aria-checked', 'false')
    }
  })

  it('Select All keeps one already ticked, and Clear All unticks it', () => {
    render(<Form />)

    tick('Tasks: Write')
    press('Select All')
    expect(sent()).toEqual(['tasks:write', ...COMMON_SCOPES])

    press('Clear All')
    expect(sent()).toEqual([])
    expect(screen.getByLabelText('Tasks: Write')).toHaveAttribute('aria-checked', 'false')
  })
})

describe('the create-key form: a public key', () => {
  it('is not offered the server-key scopes', () => {
    render(<Form />)

    chooseKeyType('public')

    for (const label of SERVER_ONLY_LABELS) {
      expect(screen.queryByLabelText(label)).not.toBeInTheDocument()
    }
    expect(screen.getByLabelText('Chat')).toBeInTheDocument()
  })

  it('is never sent one that was ticked before the type changed', () => {
    render(<Form />)

    tick('Chat')
    tick('Tasks: Write')
    tick('Agents: Chat')
    chooseKeyType('public')

    expect(sent()).toEqual(['chat'])
  })

  it('with only server-key scopes ticked has no permission, and says so', () => {
    render(<Form />)

    tick('Tasks: Read')
    expect(refusal()).toBe('')

    chooseKeyType('public')

    expect(sent()).toEqual([])
    expect(refusal()).toBe(NO_PERMISSION)
  })

  it('gets them back, still ticked, when the type returns to server', () => {
    render(<Form />)

    tick('Agents: Write')
    chooseKeyType('public')
    chooseKeyType('server')

    expect(screen.getByLabelText('Agents: Write')).toHaveAttribute('aria-checked', 'true')
    expect(sent()).toEqual(['agents:write'])
  })
})

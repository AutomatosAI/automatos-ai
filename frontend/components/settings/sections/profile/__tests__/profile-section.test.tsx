/**
 * PRD-293 US-403 — Settings → Profile on the section frame, each edition:
 *   local      → the operator's profile from GET /api/profile; Save sends only the changed fields through
 *                PUT /api/profile; a refused save shows the server's sentence and keeps the edit; a failed read
 *                shows the failed card with Retry and no form; leaving with an edit asks; read-only draws text.
 *   hosted     → the sign-in provider's account panel, on hash routing, without the delete-account block;
 *                no Save bar and no call to the profile API.
 *   enterprise → read-only: the read-only line, the person and the workspace as text, and who changes them.
 * Every edition: one head (the shell's), the workspace's ID with Copy, the edition with the reported version.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ getProfile: vi.fn(), updateProfile: vi.fn(), getSystemHealth: vi.fn() }))
const clerk = vi.hoisted(() => ({ useUser: vi.fn(), panelProps: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  usePathname: () => '/settings/profile',
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: '00000000-0000-0000-0000-0000000000aa' }, isLoading: false }),
}))
vi.mock('@clerk/nextjs', () => ({
  useUser: clerk.useUser,
  UserProfile: (props: Record<string, unknown>) => {
    clerk.panelProps(props)
    return <div data-testid="clerk-user-profile" />
  },
}))

import { SECTION_LEAVE_DIALOG_TEST_ID, SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import { SectionView } from '@/components/settings/shell/section-view'
import type { AuthEdition } from '@/lib/auth-edition'
import { PROFILE_MANAGED_NOTE } from '@/lib/enterprise/messages'
import { EnterpriseSessionContext } from '@/lib/enterprise/session-context'
import type { EnterpriseSession } from '@/lib/enterprise/session-context'
import { settingsSection } from '@/lib/settings/sections'
import { ProfileSection } from '../profile-section'

const LOCAL_PROFILE = {
  edition: 'local',
  editable: true,
  id: 1,
  email: 'local@automatos.local',
  name: 'Local Operator',
  username: 'local',
  avatar_url: null,
  system_role: 'super_admin',
  email_note: 'Email is the operator lookup key — it is set by LOCAL_OPERATOR_EMAIL in .env and cannot be changed here.',
}

function enterpriseSession(workspaceRole: string | null = 'editor'): EnterpriseSession {
  return {
    status: 'signed-in',
    workspaceId: 'ws-1',
    signOut: async () => {},
    who: {
      edition: 'enterprise',
      person: { id: 7, email: 'ada@example.test', name: 'Ada Example', system_role: 'user' },
      workspaces: [{ id: 'ws-1', name: 'Research', role: workspaceRole }],
      in_no_workspace: false,
      default_workspace_id: null,
    },
  }
}

function refusal(status: number, message: string): Error {
  return Object.assign(new Error(message), { status })
}

interface DrawOptions {
  readonly readOnly?: boolean
  readonly extra?: ReactNode
  readonly session?: EnterpriseSession
}

/** The section inside the shell's own view of it, as the Settings page draws it. */
function draw(edition: AuthEdition, { readOnly = false, extra = null, session = enterpriseSession() }: DrawOptions = {}) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <EnterpriseSessionContext.Provider value={session}>
        <SectionView section={settingsSection('profile')} groupLabel="You" access={readOnly ? 'read' : 'edit'}>
          <ProfileSection isOperator={false} readOnly={readOnly} edition={edition} />
        </SectionView>
        {extra}
      </EnterpriseSessionContext.Provider>
    </QueryClientProvider>,
  )
}

function saveBar() {
  return screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)
}

async function pressSave() {
  await act(async () => { fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Save' })) })
}

beforeEach(() => {
  api.getProfile.mockReset()
  api.updateProfile.mockReset()
  api.getSystemHealth.mockReset()
  api.getSystemHealth.mockResolvedValue({ overall_status: 'healthy', version: '0.12.0-rc.1' })
  clerk.useUser.mockReset()
  clerk.useUser.mockReturnValue({ isLoaded: true, isSignedIn: true, user: { id: 'user_1' } })
  clerk.panelProps.mockReset()
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('Settings → Profile, every edition', () => {
  it.each(['local', 'saas', 'enterprise'] as const)('%s: one head, the shell\'s', async (edition) => {
    api.getProfile.mockResolvedValue(LOCAL_PROFILE)
    draw(edition)
    expect(await screen.findByTestId('profile-install')).toBeInTheDocument()
    const heads = screen.getAllByRole('heading', { level: 1 })
    expect(heads).toHaveLength(1)
    expect(heads[0]).toHaveTextContent('Profile')
    expect(screen.queryByRole('button', { name: /back/i })).toBeNull()
  })

  it.each([
    ['local', 'Local edition'],
    ['saas', 'Hosted edition'],
    ['enterprise', 'Enterprise edition'],
  ] as const)('%s shows its edition and the version the API reports', async (edition, label) => {
    api.getProfile.mockResolvedValue(LOCAL_PROFILE)
    draw(edition)
    await waitFor(() => expect(screen.getByTestId('install-version')).toHaveTextContent(`${label} · version 0.12.0-rc.1`))
  })

  it('shows the edition and no made-up version when the API does not report one', async () => {
    api.getProfile.mockResolvedValue(LOCAL_PROFILE)
    api.getSystemHealth.mockRejectedValue(new Error('The API is not reachable.'))
    draw('local')
    const line = await screen.findByTestId('install-version')
    await waitFor(() => expect(api.getSystemHealth).toHaveBeenCalled())
    expect(line).toHaveTextContent(/^Local edition$/)
  })

  it('copies the workspace ID', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined)
    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true })
    api.getProfile.mockResolvedValue(LOCAL_PROFILE)
    draw('local')
    const card = within(await screen.findByTestId('profile-workspace-id'))
    expect(card.getByTestId('profile-workspace-id-value')).toHaveTextContent('00000000-0000-0000-0000-0000000000aa')
    await act(async () => { fireEvent.click(card.getByRole('button', { name: 'Copy the workspace ID' })) })
    expect(writeText).toHaveBeenCalledWith('00000000-0000-0000-0000-0000000000aa')
    expect(card.getByRole('button', { name: 'Copy the workspace ID' })).toHaveTextContent('Copied')
  })
})

describe('Settings → Profile, local edition', () => {
  it('draws the operator form from GET /api/profile, the email as text with its note, and no sign-in provider', async () => {
    api.getProfile.mockResolvedValue(LOCAL_PROFILE)
    draw('local')
    expect(((await screen.findByLabelText('Display name')) as HTMLInputElement).value).toBe('Local Operator')
    expect((screen.getByLabelText('Username') as HTMLInputElement).value).toBe('local')
    expect((screen.getByLabelText('Avatar URL') as HTMLInputElement).value).toBe('')
    const email = within(screen.getByTestId('profile-email'))
    expect(email.getByTestId('setting-row-value')).toHaveTextContent('local@automatos.local')
    expect(email.getByText(/LOCAL_OPERATOR_EMAIL/)).toBeInTheDocument()
    expect(email.queryByRole('textbox')).toBeNull()
    expect(screen.getByLabelText('Avatar initials')).toHaveTextContent('LO')
    expect(api.getProfile).toHaveBeenCalledTimes(1)
    expect(clerk.useUser).not.toHaveBeenCalled()
    expect(saveBar()).toBeNull()
  })

  it('Save sends only the changed field, then the bar goes and the form holds what was saved', async () => {
    api.getProfile.mockResolvedValue(LOCAL_PROFILE)
    api.updateProfile.mockResolvedValue({ ...LOCAL_PROFILE, name: 'Test Operator' })
    draw('local')
    fireEvent.change(await screen.findByLabelText('Display name'), { target: { value: 'Test Operator' } })
    expect(saveBar()).toHaveTextContent('on Your profile')
    expect(screen.getByLabelText('Avatar initials')).toHaveTextContent('TO')
    await pressSave()
    expect(api.updateProfile).toHaveBeenCalledOnce()
    expect(api.updateProfile).toHaveBeenCalledWith({ name: 'Test Operator' })
    await waitFor(() => expect(saveBar()).toBeNull())
    expect((screen.getByLabelText('Display name') as HTMLInputElement).value).toBe('Test Operator')
  })

  it('typing the saved value back is no change', async () => {
    api.getProfile.mockResolvedValue(LOCAL_PROFILE)
    draw('local')
    const username = await screen.findByLabelText('Username')
    fireEvent.change(username, { target: { value: 'other' } })
    expect(saveBar()).not.toBeNull()
    fireEvent.change(username, { target: { value: 'local' } })
    expect(saveBar()).toBeNull()
  })

  it('a refused save shows the server\'s sentence and keeps the edit', async () => {
    api.getProfile.mockResolvedValue(LOCAL_PROFILE)
    api.updateProfile.mockRejectedValue(refusal(409, 'username is already taken'))
    draw('local')
    fireEvent.change(await screen.findByLabelText('Username'), { target: { value: 'taken' } })
    await pressSave()
    expect(within(saveBar() as HTMLElement).getByRole('alert')).toHaveTextContent('Your profile was not saved: username is already taken')
    expect((screen.getByLabelText('Username') as HTMLInputElement).value).toBe('taken')
  })

  it('makes a refused field list (422) readable', async () => {
    api.getProfile.mockResolvedValue(LOCAL_PROFILE)
    const detail = JSON.stringify([{ loc: ['body', 'avatar_url'], msg: 'Value error, avatar_url must be an http(s) URL' }])
    api.updateProfile.mockRejectedValue(refusal(422, detail))
    draw('local')
    fireEvent.change(await screen.findByLabelText('Avatar URL'), { target: { value: 'ftp://x' } })
    await pressSave()
    expect(within(saveBar() as HTMLElement).getByRole('alert'))
      .toHaveTextContent('avatar_url: Value error, avatar_url must be an http(s) URL')
  })

  it('Discard puts the profile back', async () => {
    api.getProfile.mockResolvedValue(LOCAL_PROFILE)
    draw('local')
    fireEvent.change(await screen.findByLabelText('Display name'), { target: { value: 'Someone' } })
    fireEvent.click(within(saveBar() as HTMLElement).getByRole('button', { name: 'Discard' }))
    expect(saveBar()).toBeNull()
    expect((screen.getByLabelText('Display name') as HTMLInputElement).value).toBe('Local Operator')
  })

  it('shows the failed card with Retry and no form when the read fails; Retry reads again', async () => {
    api.getProfile.mockRejectedValueOnce(new Error('offline'))
    draw('local')
    expect(await screen.findByText('Profile did not load')).toBeInTheDocument()
    expect(screen.queryByLabelText('Display name')).toBeNull()
    expect(saveBar()).toBeNull()
    api.getProfile.mockResolvedValue(LOCAL_PROFILE)
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByLabelText('Display name')).toBeInTheDocument()
    expect(api.getProfile).toHaveBeenCalledTimes(2)
  })

  it('asks before leaving the section with an unsaved edit', async () => {
    api.getProfile.mockResolvedValue(LOCAL_PROFILE)
    draw('local', { extra: <a href="/settings/notifications">Notifications</a> })
    fireEvent.change(await screen.findByLabelText('Display name'), { target: { value: 'Someone' } })
    fireEvent.click(screen.getByText('Notifications'))
    expect(screen.getByTestId(SECTION_LEAVE_DIALOG_TEST_ID)).toBeInTheDocument()
    expect(screen.getByText('Profile has unsaved changes on Your profile. Save them before you leave?')).toBeInTheDocument()
  })

  it('read-only draws every field as text, with no input and no Save', async () => {
    api.getProfile.mockResolvedValue(LOCAL_PROFILE)
    draw('local', { readOnly: true })
    expect(await screen.findByTestId('profile-name')).toHaveTextContent('Local Operator')
    expect(screen.getByTestId('read-only-line')).toBeInTheDocument()
    expect(screen.queryByRole('textbox')).toBeNull()
    expect(saveBar()).toBeNull()
  })
})

describe('Settings → Profile, hosted edition', () => {
  it('draws the sign-in provider\'s account panel on hash routing, without deleting the account, and no Save', async () => {
    draw('saas')
    expect(await screen.findByTestId('clerk-user-profile')).toBeInTheDocument()
    const props = clerk.panelProps.mock.calls[0][0] as { routing: string; appearance: { elements: Record<string, unknown> } }
    expect(props.routing).toBe('hash')
    expect(props.appearance.elements.profileSection__danger).toEqual({ display: 'none' })
    expect(screen.queryByText('Delete Account')).toBeNull()
    expect(screen.queryByText('Change Password')).toBeNull()
    expect(api.getProfile).not.toHaveBeenCalled()
    expect(screen.queryByLabelText('Display name')).toBeNull()
    expect(screen.getByTestId('profile-workspace-id')).toBeInTheDocument()
    expect(saveBar()).toBeNull()
  })

  it('shows the loading shape until the provider knows who is signed in', () => {
    clerk.useUser.mockReturnValue({ isLoaded: false, isSignedIn: undefined, user: undefined })
    draw('saas')
    expect(screen.getByTestId('page-loading')).toBeInTheDocument()
    expect(screen.queryByTestId('clerk-user-profile')).toBeNull()
  })

  it('says to sign in, with no panel, when nobody is signed in', () => {
    clerk.useUser.mockReturnValue({ isLoaded: true, isSignedIn: false, user: null })
    draw('saas')
    expect(screen.getByTestId('profile-signed-out')).toHaveTextContent('Sign in to see your account.')
    expect(screen.queryByTestId('clerk-user-profile')).toBeNull()
  })
})

describe('Settings → Profile, enterprise edition', () => {
  it('is read-only: the line, the person and the workspace as text, and who changes them', async () => {
    draw('enterprise')
    expect(screen.getByTestId('read-only-line')).toHaveTextContent("Changed in your organisation's sign-in.")
    expect(screen.getByText(PROFILE_MANAGED_NOTE)).toBeInTheDocument()
    expect(within(screen.getByTestId('profile-name')).getByTestId('setting-row-value')).toHaveTextContent('Ada Example')
    expect(within(screen.getByTestId('profile-email')).getByTestId('setting-row-value')).toHaveTextContent('ada@example.test')
    expect(screen.getByTestId('profile-email')).toHaveTextContent("Changed in your organisation's sign-in.")
    expect(screen.getByTestId('profile-workspace-name')).toHaveTextContent('Research')
    expect(screen.getByTestId('profile-workspace-role')).toHaveTextContent('editor')
    expect(screen.queryByRole('textbox')).toBeNull()
    expect(saveBar()).toBeNull()
    expect(api.getProfile).not.toHaveBeenCalled()
    expect(clerk.useUser).not.toHaveBeenCalled()
  })

  it('shows an empty role as not set, not a made-up one, when the member row holds none', () => {
    draw('enterprise', { session: enterpriseSession(null) })
    expect(within(screen.getByTestId('profile-workspace-role')).getByTestId('setting-row-value')).toHaveTextContent('Not set')
  })

  it('draws the read-only line once when the shell has drawn it already', () => {
    draw('enterprise', { readOnly: true })
    expect(screen.getAllByTestId('read-only-line')).toHaveLength(1)
  })
})

describe('Settings → Profile, typing while a save is out', () => {
  it('keeps a name typed during the save, unsaved, and clears only what was sent', async () => {
    api.getProfile.mockResolvedValue(LOCAL_PROFILE)
    let finish: () => void = () => undefined
    api.updateProfile.mockReturnValue(new Promise((resolve) => { finish = () => resolve({ ...LOCAL_PROFILE, name: 'Test Operator' }) }))
    draw('local')
    fireEvent.change(await screen.findByLabelText('Display name'), { target: { value: 'Test Operator' } })
    await pressSave()
    fireEvent.change(screen.getByLabelText('Display name'), { target: { value: 'Test Operator Two' } })
    await act(async () => { finish() })
    expect(api.updateProfile).toHaveBeenCalledWith({ name: 'Test Operator' })
    expect((screen.getByLabelText('Display name') as HTMLInputElement).value).toBe('Test Operator Two')
    expect(saveBar()).not.toBeNull()
  })
})

/**
 * PRD-301 — what the tests of the Appearance pages' look share: the stand-ins for the derivation, the check and the paint
 * (another story's modules), a fake server behind the mocked apiClient, and a render inside a fresh query client.
 * Each test file mocks its modules itself (vi.mock is hoisted per file) with the factories below.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen, within } from '@testing-library/react'
import type { ComponentType } from 'react'
import type { Mock } from 'vitest'

import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import { SECTION_SAVE_BAR_TEST_ID } from '@/components/settings/parts/section-frame'
import type { StudioColours, StudioLook, StudioLookError, StudioLookState, StudioTone } from '@/lib/studio-look/contract'

export interface FakeLookApi {
  readonly getStudioLook: Mock
  readonly putMyStudioLook: Mock
  readonly putWorkspaceStudioLook: Mock
}

/** The stand-in check: what it answers for a look's colours, set by each test. */
export interface CheckWorld {
  answer: (colours: StudioColours) => StudioLookError[]
  fix: string
}

/** lib/studio-look/paint.ts stood in: one variable and one attribute, enough to see the draft reach the preview. */
export const fakePaint = {
  studioLookVars: (look: StudioLook, tone: StudioTone) => ({ '--radius': `${look.shape.radius}px`, '--tone-seen': tone }),
  studioLookAttributes: (look: StudioLook) => ({ 'data-look-motion': look.motion }),
}

/** lib/studio-look/fonts.ts stood in: the web's own families, which the fake paint does not read. */
export const fakeWebFonts = { STUDIO_WEB_FONTS: [] }

/** The server: answers the read with `state`, and each write with it too (or with the failure given). */
export function serveLook(api: FakeLookApi, state: StudioLookState, refusal?: Error): void {
  api.getStudioLook.mockResolvedValue(state)
  api.putMyStudioLook.mockImplementation(() => (refusal ? Promise.reject(refusal) : Promise.resolve(state)))
  api.putWorkspaceStudioLook.mockImplementation(() => (refusal ? Promise.reject(refusal) : Promise.resolve(state)))
}

/** A 422 as apiClient throws it: the server's sentence, its status and its body. */
export function lookRefusal(errors: readonly StudioLookError[]): Error {
  return Object.assign(new Error('This look does not read.'), { status: 422, body: { detail: 'This look does not read.', errors } })
}

export function renderSection(Section: ComponentType<SectionBodyProps>, readOnly = false) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <Section isOperator={false} readOnly={readOnly} />
    </QueryClientProvider>,
  )
}

export function saveBar(): HTMLElement | null {
  return screen.queryByTestId(SECTION_SAVE_BAR_TEST_ID)
}

export async function pressSave(): Promise<void> {
  const bar = saveBar()
  if (bar === null) throw new Error('no Save bar')
  await act(async () => { fireEvent.click(within(bar).getByRole('button', { name: 'Save' })) })
}

/** Opens every card of the editor: they start closed (PRD-315 1.13). */
export function openAllCards(): void {
  fireEvent.click(screen.getByRole('button', { name: 'Open all' }))
}

export function group(name: 'colours' | 'fonts' | 'shape' | 'density') {
  return within(screen.getByTestId(`look-group-${name}`))
}

/** Picks a preset (or the Workspace look card) by its name. */
export function pickPreset(name: string): void {
  const cards = within(screen.getByTestId('look-presets')).getAllByTestId('preset-card')
  const card = cards.find((each) => within(each).queryByText(name) !== null)
  if (card === undefined) throw new Error(`no preset card ${name}`)
  fireEvent.click(card)
}

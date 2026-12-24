/**
 * Settings has 25 sections and draws one: a section's code is fetched when that section is opened, and the shape of a
 * loading section holds its place until it is there. Each stand-in below notes that its module was loaded.
 */
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const loaded = vi.hoisted(() => [] as string[])

vi.mock('next/dynamic', async () => ({ default: (await import('./dynamic-double')).dynamicDouble }))
vi.mock('@/components/settings/sections/about/about-section', () => {
  loaded.push('about')
  return { AboutSection: () => <p>About this install</p> }
})
vi.mock('@/components/settings/sections/billing/billing-section', () => {
  loaded.push('billing')
  return { BillingSection: () => <p>The plan</p> }
})
vi.mock('@/components/settings/sections/appearance/appearance-section', () => {
  loaded.push('appearance')
  return { AppearanceSection: () => <p>The look</p> }
})
vi.mock('@/components/settings/sections/credential-store/credential-store-head-action', () => {
  loaded.push('credentials action')
  return { CredentialStoreHeadAction: () => <button type="button">Add a credential</button> }
})
vi.mock('@/components/settings/sections/api-keys/api-keys-head-action', () => ({
  ApiKeysHeadAction: () => <button type="button">Create a key</button>,
}))
vi.mock('@/components/settings/sections/channels/channels-head-action', () => ({
  ChannelsHeadAction: () => <button type="button">Connect a channel</button>,
}))

import { SectionBody, sectionHeadAction } from '../section-bodies'

afterEach(cleanup)

describe('a Settings section loads when it is opened', () => {
  it('holds its place while its code is on the way, and brings no other section', async () => {
    expect(loaded).toEqual([])
    render(<SectionBody id="about" isOperator readOnly={false} />)
    expect(screen.getByTestId('section-loading')).toBeInTheDocument()

    expect(await screen.findByText('About this install')).toBeInTheDocument()
    expect(screen.queryByTestId('section-loading')).toBeNull()
    expect(loaded).toEqual(['about'])
  })

  it('a reader has no head action, so none is fetched; the others get it once its code is there', async () => {
    expect(sectionHeadAction({ id: 'credentials', isOperator: false, readOnly: true })).toBeNull()
    expect(loaded).not.toContain('credentials action')

    render(<>{sectionHeadAction({ id: 'credentials', isOperator: false, readOnly: false })}</>)
    expect(await screen.findByRole('button', { name: 'Add a credential' })).toBeInTheDocument()
  })

  it.each([
    ['channels', 'Connect a channel'],
    ['credentials', 'Add a credential'],
    ['api-keys', 'Create a key'],
  ] as const)('the head of %s is drawn at once, and its action joins it when its code is there', async (id, action) => {
    render(<><h2>The head</h2>{sectionHeadAction({ id, isOperator: false, readOnly: false })}</>)
    expect(screen.getByRole('heading', { name: 'The head' })).toBeInTheDocument()
    expect(await screen.findByRole('button', { name: action })).toBeInTheDocument()
  })
})

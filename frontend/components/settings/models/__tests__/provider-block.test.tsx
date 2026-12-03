/**
 * PRD-287 §4.5 — one provider's block, rendered on its own: the region Bedrock's block states.
 */
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

vi.mock('@/lib/api-client', () => ({ apiClient: { get: vi.fn(), post: vi.fn(), put: vi.fn(), delete: vi.fn() } }))
vi.mock('../../own-server/own-server-models-dialog', () => ({ OwnServerModelsDialog: () => null }))

import { group } from '@/components/models/__tests__/model-fixtures'
import type { ApiKeyOut } from '../../api-keys-types'
import { ProviderBlock } from '../provider-block'
import type { KeyAccess } from '../provider-block'

const MANAGER: KeyAccess = { canManage: true, roleKnown: true, keysKept: false, locked: false, isSystemAdmin: false }

function savedKey(provider: string): ApiKeyOut {
  return {
    id: 1, provider, display_name: null, masked_key: 'sk-...0001', is_active: true, last_used_at: null,
    usage_count: 0, created_at: '2026-12-01T00:00:00Z', validation: null, base_url: null,
  }
}

function renderBlock(provider: string, label: string, regionOf: string | null) {
  return render(
    <ProviderBlock
      row={{
        provider: { value: provider, label }, keys: [savedKey(provider)], byokOn: true, hasPlatformKey: false,
        testingKeyId: null, onToggleByok: vi.fn(), onTest: vi.fn(), onDelete: vi.fn(),
      }}
      group={group({ provider, label, region: regionOf })}
      access={MANAGER}
      addressLabel="Endpoint"
      syncable={false}
      syncing={false}
      onSync={vi.fn()}
      onReplace={vi.fn()}
    />,
  )
}

afterEach(cleanup)

describe('the region on Bedrock’s block', () => {
  it('says which region the install’s Bedrock calls go to', () => {
    renderBlock('bedrock', 'AWS Bedrock', 'eu-west-1')

    expect(screen.getByTestId('bedrock-region').textContent).toBe('Region: eu-west-1')
  })

  it('is not drawn on a provider that has none', () => {
    renderBlock('anthropic', 'Anthropic', null)

    expect(screen.queryByTestId('bedrock-region')).toBeNull()
  })
})

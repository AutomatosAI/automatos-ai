import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import React from 'react'

import { ConnectorCredentialForm } from '../connector-credential-form'

const mockGetByName = vi.fn()
const mockCreateCredential = vi.fn()

vi.mock('@/lib/api/credentials', () => ({
  getCredentialTypeByName: (...args: unknown[]) => mockGetByName(...args),
  createCredential: (...args: unknown[]) => mockCreateCredential(...args),
  updateCredential: vi.fn(),
  deleteCredential: vi.fn(),
}))
// Saving goes through useStepUp (`useCredentialRequests`); credential-create-step-up.test.tsx proves the prompt.
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))

afterEach(() => {
  cleanup()
  mockGetByName.mockReset()
  mockCreateCredential.mockReset()
})

describe('ConnectorCredentialForm', () => {
  it('resolves credential_type_id by driver name and submits a github_app credential', async () => {
    mockGetByName.mockResolvedValueOnce({ id: 42, name: 'github_app' })
    mockCreateCredential.mockResolvedValueOnce({ id: 99, name: 'acme-gh' })
    const onCreated = vi.fn().mockResolvedValue(undefined)
    const onCancel = vi.fn()

    render(<ConnectorCredentialForm onCreated={onCreated} onCancel={onCancel} />)

    fireEvent.change(screen.getByLabelText('Connection Name'), { target: { value: 'acme-gh' } })
    fireEvent.change(screen.getByLabelText('App ID'), { target: { value: '12345' } })
    fireEvent.change(screen.getByLabelText('Installation ID'), { target: { value: '67890' } })
    fireEvent.change(screen.getByLabelText('Private Key (PEM)'), {
      target: { value: 'mock-pem-key-body' },
    })

    fireEvent.click(screen.getByRole('button', { name: /Save Connection/i }))

    await waitFor(() => expect(mockGetByName).toHaveBeenCalledWith('github_app'))
    expect(mockCreateCredential).toHaveBeenCalledWith({
      name: 'acme-gh',
      credential_type_id: 42,
      credential_data: {
        app_id: '12345',
        installation_id: '67890',
        private_key_pem: 'mock-pem-key-body',
      },
      environment: 'production',
      description: undefined,
    })
    expect(onCreated).toHaveBeenCalledWith('acme-gh')
  })

  it('switches fields cleanly when choosing mtls_client_cert', () => {
    render(<ConnectorCredentialForm onCreated={vi.fn()} onCancel={vi.fn()} />)
    fireEvent.change(screen.getByLabelText('Connection Type'), { target: { value: 'mtls_client_cert' } })
    expect(screen.getByLabelText('Client Certificate (PEM)')).toBeInTheDocument()
    expect(screen.getByLabelText('Client Private Key (PEM)')).toBeInTheDocument()
  })

  it('does not toggle key masking when clicking the Private Key label text', () => {
    render(<ConnectorCredentialForm onCreated={vi.fn()} onCancel={vi.fn()} />)
    expect(screen.getByRole('button', { name: 'Show key' })).toBeInTheDocument()
    fireEvent.click(screen.getByText('Private Key (PEM)'))
    expect(screen.getByRole('button', { name: 'Show key' })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Show key' }))
    expect(screen.getByRole('button', { name: 'Hide key' })).toBeInTheDocument()
  })
})

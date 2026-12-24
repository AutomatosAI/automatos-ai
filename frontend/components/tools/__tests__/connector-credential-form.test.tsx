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

  it('offers only kinds with a real use (no unused mTLS or AWS IAM) and switches fields cleanly for http_basic_auth (PRD-318 US-303.4)', () => {
    render(<ConnectorCredentialForm onCreated={vi.fn()} onCancel={vi.fn()} />)
    const select = screen.getByLabelText('Connection Type') as HTMLSelectElement
    const values = Array.from(select.options).map((o) => o.value)
    expect(values).toEqual(['github_app', 'generic_api', 'http_basic_auth'])
    expect(values).not.toContain('github_api')
    expect(values).not.toContain('mtls_client_cert')
    expect(values).not.toContain('aws_iam_workload_identity')

    fireEvent.change(select, { target: { value: 'http_basic_auth' } })
    expect(screen.getByLabelText(/Base URL/i)).toBeInTheDocument()
    expect(screen.getByLabelText(/Username \/ Email/i)).toBeInTheDocument()
    expect(screen.getByLabelText(/Password \/ API Token/i)).toBeInTheDocument()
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

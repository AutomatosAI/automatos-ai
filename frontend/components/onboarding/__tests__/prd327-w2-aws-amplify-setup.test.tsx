/**
 * PRD-327 Wave 2 (US-204) — AWS Amplify Hosting CloudFormation Quick-Create,
 * local YAML/CLI fallback, and deep-link allowlist tests.
 */
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const { apiGet, apiRequest, apiRequestBlob } = vi.hoisted(() => ({
  apiGet: vi.fn(),
  apiRequest: vi.fn(),
  apiRequestBlob: vi.fn(),
}))

vi.mock('@/lib/api-client', () => ({
  apiClient: {
    get: apiGet,
    request: apiRequest,
    requestBlob: apiRequestBlob,
  },
}))

vi.mock('@/lib/theme-host/api', () => ({
  useStepUp: <T extends (...args: never[]) => unknown>(fn: T) => fn,
}))

vi.mock('@/lib/edition-name', () => ({
  isEnterprise: false,
}))

import { AwsAmplifySetupSection } from '@/components/onboarding/aws-amplify-setup-section'
import {
  isAllowedSetupDeepLink,
  SetupConnectionCard,
} from '@/components/onboarding/setup-connection-card'
import type { TurnSetupConnection } from '@/types'

const QUICK_CREATE_URL =
  'https://console.aws.amazon.com/cloudformation/home?region=eu-north-1#/stacks/quickcreate?stackName=automatos-amplify'

const AMPLIFY_SETUP: TurnSetupConnection = {
  credentialType: 'aws_amplify_hosting',
  displayName: 'AWS Amplify Hosting',
  category: 'deploy_target',
  deepLinkUrl: 'https://console.aws.amazon.com/amplify/home',
  deepLinkLabel: 'Open AWS Amplify Console',
  setupSteps: ['Launch the CloudFormation stack or paste your scoped IAM credentials.'],
  requiredScopes: ['amplify:CreateDeployment', 'amplify:StartDeployment'],
  fields: [
    { name: 'app_id', label: 'Amplify App ID', kind: 'text', required: true, placeholder: 'd1234567890' },
    { name: 'region', label: 'AWS Region', kind: 'text', required: true, placeholder: 'eu-north-1' },
    { name: 'role_arn', label: 'Cross-Account IAM Role ARN', kind: 'text', required: false, placeholder: 'arn:aws:iam::123456789012:role/AutomatosAmplifyDeploy' },
  ],
  slotName: null,
  reason: null,
  supportsVaultRef: true,
}

beforeEach(() => {
  apiGet.mockReset()
  apiRequest.mockReset()
})

afterEach(() => {
  cleanup()
})

describe('PRD-327 Wave 2 AWS Amplify Setup Section & Deep-Link Allowlist', () => {
  it('renders Quick-Create button, ExternalId, and guidance when quick_create_available=true', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined)
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText },
    })

    apiGet.mockResolvedValueOnce({
      provider: 'aws_amplify_hosting',
      external_id: 'amts-ws-1234abcd',
      quick_create_available: true,
      quick_create_url: QUICK_CREATE_URL,
      default_region: 'eu-north-1',
      recommended_regions: ['eu-north-1', 'eu-west-1', 'us-east-1'],
      template_download_url: '/api/v1/pdlc/deploy-targets/aws-amplify/cloudformation-template',
      cli_deploy_command: 'aws cloudformation deploy --template-file automatos-amplify.yaml',
    })

    render(<SetupConnectionCard setup={AMPLIFY_SETUP} canManage />)

    expect(await screen.findByTestId('aws-amplify-setup-section')).toBeInTheDocument()
    expect(apiGet).toHaveBeenCalledWith('/api/v1/pdlc/deploy-targets/aws-amplify/setup-meta')
    expect(screen.getByTestId('aws-amplify-external-id')).toHaveTextContent('amts-ws-1234abcd')

    const quickCreateLink = screen.getByRole('link', { name: /Launch CloudFormation Stack in AWS/i })
    expect(quickCreateLink).toHaveAttribute('href', QUICK_CREATE_URL)
    expect(quickCreateLink).toHaveAttribute('target', '_blank')
    expect(quickCreateLink).toHaveAttribute('rel', 'noopener noreferrer')
    expect(screen.queryByTestId('aws-amplify-local-fallback')).toBeNull()

    // Deep link in card header is admitted for AWS Amplify Console
    expect(screen.getByTestId('setup-connection-deep-link')).toHaveAttribute(
      'href',
      'https://console.aws.amazon.com/amplify/home',
    )

    // Guidance mentions SCP region locks and both IAM Role + Access Keys modes
    expect(screen.getByText(/AWS Organizations SCP/i)).toBeInTheDocument()
    expect(screen.getByText(/Cross-Account IAM Role \(Recommended\)/i)).toBeInTheDocument()
    expect(screen.getByText(/Scoped IAM Access Keys \(Local fallback\)/i)).toBeInTheDocument()

    // Copy External ID copies exact ExternalId value
    fireEvent.click(screen.getByTestId('aws-amplify-copy-external-id'))
    await waitFor(() => expect(writeText).toHaveBeenCalledWith('amts-ws-1234abcd'))
  })

  it('shows Download CloudFormation YAML and copyable CLI snippet when quick_create_available=false', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined)
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText },
    })

    const cliCmd =
      'aws cloudformation deploy --stack-name automatos-amplify --template-file automatos-amplify.yaml --region eu-north-1'
    apiGet.mockResolvedValueOnce({
      provider: 'aws_amplify_hosting',
      external_id: 'amts-ws-local99',
      quick_create_available: false,
      quick_create_url: null,
      default_region: 'eu-north-1',
      recommended_regions: ['eu-north-1', 'us-east-1'],
      template_download_url: '/api/v1/pdlc/deploy-targets/aws-amplify/cloudformation-template',
      cli_deploy_command: cliCmd,
    })

    render(<AwsAmplifySetupSection />)

    expect(await screen.findByTestId('aws-amplify-local-fallback')).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: /Launch CloudFormation Stack in AWS/i })).toBeNull()

    apiRequestBlob.mockResolvedValueOnce(new Blob(['AWSTemplateFormatVersion: 2010-09-09'], { type: 'text/yaml' }))
    const createUrlSpy = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:mock-cfn')
    const revokeUrlSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {})
    const downloadBtn = screen.getByTestId('aws-amplify-download-yaml')
    fireEvent.click(downloadBtn)
    await waitFor(() =>
      expect(apiRequestBlob).toHaveBeenCalledWith(
        '/api/v1/pdlc/deploy-targets/aws-amplify/cloudformation-template',
        { method: 'GET' },
      ),
    )
    createUrlSpy.mockRestore()
    revokeUrlSpy.mockRestore()

    expect(screen.getByTestId('aws-amplify-cli-command')).toHaveTextContent(cliCmd)
    fireEvent.click(screen.getByTestId('aws-amplify-copy-cli'))
    await waitFor(() => expect(writeText).toHaveBeenCalledWith(cliCmd))
  })

  it('degrades cleanly when setup-meta fetch fails', async () => {
    apiGet.mockRejectedValueOnce(new Error('503 Service Unavailable'))
    render(<AwsAmplifySetupSection />)

    await waitFor(() =>
      expect(apiGet).toHaveBeenCalledWith('/api/v1/pdlc/deploy-targets/aws-amplify/setup-meta'),
    )
    expect(screen.queryByTestId('aws-amplify-setup-section')).toBeNull()
  })

  it('admits AWS Amplify and CloudFormation Console URLs and rejects non-allowlisted URLs', () => {
    expect(isAllowedSetupDeepLink('https://console.aws.amazon.com/amplify/home')).toBe(true)
    expect(isAllowedSetupDeepLink('https://console.aws.amazon.com/amplify/')).toBe(true)
    expect(isAllowedSetupDeepLink(QUICK_CREATE_URL)).toBe(true)
    expect(isAllowedSetupDeepLink('https://console.firebase.google.com/')).toBe(true)

    expect(isAllowedSetupDeepLink('https://evil.example/amplify/home')).toBe(false)
    expect(isAllowedSetupDeepLink('https://console.aws.amazon.com/iam/home')).toBe(false)
    expect(isAllowedSetupDeepLink('https://console.aws.amazon.com/amplify/../iam/home')).toBe(false)
    expect(isAllowedSetupDeepLink('http://console.aws.amazon.com/amplify/home')).toBe(false)
    expect(isAllowedSetupDeepLink('https://console.aws.amazon.com:8443/amplify/home')).toBe(false)
    expect(isAllowedSetupDeepLink('javascript:alert(1)')).toBe(false)
  })
})

import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'

const documentsQuery = vi.hoisted(() => ({
  data: [] as unknown[],
  isLoading: false,
  isError: false,
  isLoadingError: false,
  error: null as Error | null,
  refetch: vi.fn(),
}))

vi.mock('framer-motion', () => ({
  motion: { div: ({ children }: { children?: ReactNode }) => <div>{children}</div> },
}))

vi.mock('react-intersection-observer', () => ({
  useInView: () => [vi.fn(), true],
}))

vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { id: 'ws-1' }, canEdit: true }),
}))

vi.mock('@/components/theme-host/use-sub-entries-drawn', () => ({
  useSubEntriesDrawn: () => true,
}))

vi.mock('@/hooks/use-area-entrance', () => ({
  useAreaEntrance: () => false,
}))

vi.mock('@/hooks/use-studio-theme', () => ({
  useIsStudio: () => false,
}))

vi.mock('@/hooks/use-document-api', () => ({
  useDocuments: () => documentsQuery,
}))

vi.mock('../use-knowledge-section', () => ({
  useKnowledgeSection: () => 'documents',
}))

vi.mock('../use-kept-team-filter', () => ({
  useKeptTeamFilter: () => [null, vi.fn()],
}))

vi.mock('../use-document-upload', () => ({
  useDocumentUpload: () => ({
    fileInputRef: { current: null },
    uploading: false,
    onFileInputChange: vi.fn(),
    uploadFiles: vi.fn(),
    uploadFromProvider: vi.fn(),
  }),
}))

vi.mock('../documents-team-filter', () => ({
  DocumentsTeamFilter: () => <div data-testid="team-filter" />,
}))

vi.mock('../knowledge-head-actions', () => ({
  KnowledgeHeadActions: () => null,
}))

vi.mock('../knowledge-upload-modal', () => ({
  KnowledgeUploadModal: () => null,
}))

vi.mock('../document-tabs', () => ({
  DEFAULT_DOCUMENT_TAB: 'library',
  DOCUMENT_TAB_IDS: ['library'],
  DocumentTabs: () => <div data-testid="document-tabs">Document Tabs</div>,
}))

vi.mock('../document-dialogs', () => ({
  DocumentDialogs: () => null,
}))

vi.mock('../use-document-actions', () => ({
  useDocumentActions: () => ({}),
}))

vi.mock('@/components/shared/page-header', () => ({
  PageHeader: ({ title }: { title: string }) => <h1>{title}</h1>,
}))

import { DocumentManagement } from '../../document-management'

beforeEach(() => {
  documentsQuery.data = []
  documentsQuery.isLoading = false
  documentsQuery.isError = false
  documentsQuery.isLoadingError = false
  documentsQuery.error = null
  documentsQuery.refetch.mockReset()
})

afterEach(() => {
  cleanup()
})

describe('DocumentManagement loading and error states', () => {
  it('shows LoadingState while useDocuments is loading', () => {
    documentsQuery.isLoading = true

    render(<DocumentManagement />)

    expect(screen.getByRole('status', { name: 'Loading documents…' })).toBeInTheDocument()
    expect(screen.queryByTestId('document-tabs')).not.toBeInTheDocument()
  })

  it('shows ErrorState with retry when useDocuments fails', () => {
    documentsQuery.isError = true
    documentsQuery.isLoadingError = true
    documentsQuery.error = new Error('Documents API 503')

    render(<DocumentManagement />)

    expect(screen.getByRole('alert')).toBeInTheDocument()
    expect(screen.getByText('Unable to load documents')).toBeInTheDocument()
    expect(screen.getByText('Documents API 503')).toBeInTheDocument()
    expect(screen.queryByTestId('document-tabs')).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(documentsQuery.refetch).toHaveBeenCalledTimes(1)
  })

  it('keeps DocumentTabs when a background refetch fails after a successful load', () => {
    documentsQuery.data = [{ id: 1, filename: 'kept.pdf' }]
    documentsQuery.isError = true
    documentsQuery.error = new Error('Documents API 502')

    render(<DocumentManagement />)

    expect(screen.getByTestId('document-tabs')).toBeInTheDocument()
    expect(screen.queryByText('Unable to load documents')).not.toBeInTheDocument()
  })

  it('renders DocumentTabs when useDocuments succeeds', () => {
    render(<DocumentManagement />)

    expect(screen.getByTestId('document-tabs')).toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })
})

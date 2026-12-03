import { toast } from 'sonner'

import { DOWNLOAD_FAILED } from './copy'

/**
 * Downloads one document: a pre-signed URL opened in a new tab when the file is in S3, or the bytes saved under the
 * file's name when it is stored locally. Moved unchanged from document-management.tsx.
 */
export async function downloadDocument(documentId: number, filename: string): Promise<void> {
  try {
    // Get pre-signed URL from backend (mode=url returns JSON, avoids CORS redirect issues)
    const { default: apiClient } = await import('@/lib/api-client')
    const headers = await apiClient.getAuthHeaders()
    const baseUrl = apiClient.getBaseUrl()
    const response = await fetch(`${baseUrl}/api/documents/${documentId}/download?mode=url`, {
      headers,
    })

    if (!response.ok) {
      throw new Error(`Download failed (${response.status})`)
    }

    const contentType = response.headers.get('content-type') || ''

    if (contentType.includes('application/json')) {
      // S3 path: got pre-signed URL — open directly (browser handles download)
      const data = await response.json()
      window.open(data.url, '_blank')
    } else {
      // Local file fallback: response IS the file bytes
      const blob = await response.blob()
      const url = window.URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = url
      link.download = filename
      document.body.appendChild(link)
      link.click()
      document.body.removeChild(link)
      window.URL.revokeObjectURL(url)
    }
  } catch (error) {
    console.error('Error downloading document:', error)
    toast.error(DOWNLOAD_FAILED)
  }
}

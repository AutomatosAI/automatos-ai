import { toast } from 'sonner'

import { DOWNLOAD_FAILED } from './copy'

/** Clicks a link to the file. A browser may refuse a new tab once the click it answers is over, but not a download. */
function save(href: string, filename: string): void {
  const link = document.createElement('a')
  link.href = href
  link.download = filename
  document.body.appendChild(link)
  link.click()
  document.body.removeChild(link)
}

/**
 * Downloads one document: from a pre-signed URL when the file is in S3 (the server signs it as an attachment, so the
 * page stays where it is), or the bytes saved under the file's name when it is stored locally.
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
      const data = await response.json()
      save(data.url, filename)
    } else {
      // Local file fallback: response IS the file bytes
      const blob = await response.blob()
      const url = window.URL.createObjectURL(blob)
      save(url, filename)
      window.URL.revokeObjectURL(url)
    }
  } catch (error) {
    console.error('Error downloading document:', error)
    toast.error(DOWNLOAD_FAILED)
  }
}

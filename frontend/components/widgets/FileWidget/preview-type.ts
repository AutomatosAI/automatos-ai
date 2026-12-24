/**
 * The preview a file gets, from its MIME type, else from its name's extension. Kept apart from FilePreview.tsx,
 * which brings the markdown and syntax-highlighting libraries: code that every page loads can ask for a type
 * without them.
 */
import type { FilePreviewType } from './FilePreview'

export function inferPreviewType(
  filename?: string,
  mimeType?: string,
): FilePreviewType {
  const mime = (mimeType || '').toLowerCase()
  const base = (filename || '').split('/').pop() || ''
  const ext = base.split('.').pop()?.toLowerCase() || ''

  // MIME-based (most specific)
  if (mime === 'text/html' || mime === 'application/xhtml+xml') return 'html'
  if (mime === 'text/markdown' || mime === 'text/x-markdown') return 'markdown'
  if (mime === 'application/pdf') return 'pdf'
  if (mime.startsWith('image/')) return 'image'
  if (mime.startsWith('video/')) return 'video'
  if (mime.startsWith('audio/')) return 'audio'
  if (mime === 'text/csv' || mime === 'text/tab-separated-values') return 'csv'
  if (mime === 'application/json') return 'json'
  if (
    mime === 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
  )
    return 'docx'
  if (
    mime === 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet' ||
    mime === 'application/vnd.ms-excel'
  )
    return 'xlsx'

  // Extension-based fallback
  switch (ext) {
    case 'html':
    case 'htm':
      return 'html'
    case 'md':
    case 'markdown':
      return 'markdown'
    case 'pdf':
      return 'pdf'
    case 'png':
    case 'jpg':
    case 'jpeg':
    case 'gif':
    case 'webp':
    case 'svg':
    case 'bmp':
    case 'ico':
      return 'image'
    case 'mp4':
    case 'webm':
    case 'mov':
    case 'm4v':
    case 'avi':
    case 'mkv':
      return 'video'
    case 'mp3':
    case 'wav':
    case 'ogg':
    case 'flac':
    case 'm4a':
      return 'audio'
    case 'csv':
    case 'tsv':
      return 'csv'
    case 'json':
      return 'json'
    case 'docx':
      return 'docx'
    case 'xlsx':
    case 'xls':
      return 'xlsx'
    case 'txt':
    case 'log':
      return 'text'
    case '':
      return 'text'
    default:
      // Treat common code extensions as code, else text.
      return [
        'js', 'jsx', 'ts', 'tsx', 'py', 'rb', 'go', 'rs', 'java', 'c', 'cpp',
        'h', 'cs', 'php', 'swift', 'kt', 'sql', 'sh', 'bash', 'zsh', 'yaml',
        'yml', 'xml', 'css', 'scss', 'less',
      ].includes(ext)
        ? 'code'
        : 'text'
  }
}

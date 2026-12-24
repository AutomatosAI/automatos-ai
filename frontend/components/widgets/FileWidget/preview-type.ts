/**
 * The preview a file gets, from its MIME type, else from its name's extension. Kept apart from FilePreview.tsx,
 * which brings the markdown and syntax-highlighting libraries: code that every page loads can ask for a type
 * without them.
 */
import type { FilePreviewType } from './FilePreview'

const BY_MIME: ReadonlyMap<string, FilePreviewType> = new Map([
  ['text/html', 'html'],
  ['application/xhtml+xml', 'html'],
  ['text/markdown', 'markdown'],
  ['text/x-markdown', 'markdown'],
  ['application/pdf', 'pdf'],
  ['text/csv', 'csv'],
  ['text/tab-separated-values', 'csv'],
  ['application/json', 'json'],
  ['application/vnd.openxmlformats-officedocument.wordprocessingml.document', 'docx'],
  ['application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', 'xlsx'],
  ['application/vnd.ms-excel', 'xlsx'],
])

/** The kinds a MIME type names by its first part: image/png is an image. */
const BY_MIME_FAMILY: ReadonlyMap<string, FilePreviewType> = new Map([
  ['image', 'image'],
  ['video', 'video'],
  ['audio', 'audio'],
])

const EXTENSIONS: ReadonlyArray<readonly [FilePreviewType, readonly string[]]> = [
  ['html', ['html', 'htm']],
  ['markdown', ['md', 'markdown']],
  ['pdf', ['pdf']],
  ['image', ['png', 'jpg', 'jpeg', 'gif', 'webp', 'svg', 'bmp', 'ico']],
  ['video', ['mp4', 'webm', 'mov', 'm4v', 'avi', 'mkv']],
  ['audio', ['mp3', 'wav', 'ogg', 'flac', 'm4a']],
  ['csv', ['csv', 'tsv']],
  ['json', ['json']],
  ['docx', ['docx']],
  ['xlsx', ['xlsx', 'xls']],
  [
    'code',
    [
      'js', 'jsx', 'ts', 'tsx', 'py', 'rb', 'go', 'rs', 'java', 'c', 'cpp', 'h', 'cs', 'php', 'swift', 'kt',
      'sql', 'sh', 'bash', 'zsh', 'yaml', 'yml', 'xml', 'css', 'scss', 'less',
    ],
  ],
]
const BY_EXTENSION: ReadonlyMap<string, FilePreviewType> = new Map(
  EXTENSIONS.flatMap(([type, extensions]) => extensions.map((extension) => [extension, type] as const)),
)

/** The preview for a file; plain text when neither its MIME type nor its name says more. */
export function inferPreviewType(filename?: string, mimeType?: string): FilePreviewType {
  const mime = (mimeType || '').toLowerCase()
  const byMime = BY_MIME.get(mime) ?? (mime.includes('/') ? BY_MIME_FAMILY.get(mime.split('/')[0]) : undefined)
  if (byMime) return byMime
  const name = (filename || '').split('/').pop() || ''
  return BY_EXTENSION.get(name.split('.').pop()?.toLowerCase() || '') ?? 'text'
}

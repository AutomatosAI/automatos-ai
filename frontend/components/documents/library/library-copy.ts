/** The Library's words (PRD-315 4.11). */

export const STORAGE_GROUP = 'Where documents are stored'
export const ALL_DOCUMENTS = 'All documents'
export const AUTOMATOS_STORAGE_NAME = 'Automatos storage'

/** The link to Tools, where a drive is connected and disconnected. */
export const CONNECT_DRIVE = 'Connect a drive'
export const MANAGE_DRIVES = 'Manage drives'

export const READING_DRIVES = 'Checking your drives…'
export const DRIVES_UNREAD = 'Could not read your connected drives'
export const TRY_AGAIN = 'Try again'

export const DOCUMENTS_UNREAD = 'Unable to load documents'

export const EMPTY_LIBRARY = 'No documents yet'
export const EMPTY_TEAM_LIBRARY = 'No documents for this team yet'
export const EMPTY_LIBRARY_HINT = 'Upload a file, or connect a drive and sync a folder. Your agents can then search what is in it.'
export const EMPTY_STORAGE = 'Nothing uploaded yet'
export const EMPTY_STORAGE_HINT = 'Files you upload are kept here. Files from a connected drive are under its own name.'
export const UPLOAD_DOCUMENTS = 'Upload documents'
export const VIEWER_READS_ONLY = 'Viewers have read-only access'

export const SEARCH_FILES = 'Search files...'

/** "Documents (1,942)"; without a number while it is not known how many there are (PRD-315 3.3). */
export function listTitle(count: number | undefined): string {
  return count === undefined ? 'Documents' : `Documents (${count.toLocaleString()})`
}

/** A search covers only the documents loaded, so it says so while there are more. */
export function noMatchText(loaded: number, hasMore: boolean): string {
  return hasMore ? `No match in the ${loaded.toLocaleString()} documents looked through so far` : 'No files match your search'
}

/** "1 chunk", "12 chunks": how much of the document agents can search. */
export function chunksText(chunks: number): string {
  return chunks === 1 ? '1 chunk' : `${chunks.toLocaleString()} chunks`
}

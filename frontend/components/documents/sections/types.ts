/** A document as the backend lists it (`GET /api/documents/`), as far as the Knowledge Base page reads it. */
export interface BackendDocument {
  id: number
  filename: string
  original_filename?: string
  file_type?: string
  file_size?: number
  status?: string
  chunk_count?: number
  upload_date?: string
  processed_date?: string | null
  team_access?: string[]
  /** Who added it: a person, an agent, or a drive's sync (library/storage-sources.ts reads that one). */
  created_by?: string | null
  // F086: how much of the file's text the knowledge base holds
  kept_pct?: number
  partial?: boolean
}

/**
 * PRD-288 Wave 3 (§11.3, D39) — the words of Settings › Modules › a module's records: export and
 * delete. Every sentence a person reads here is in this file.
 */
export const EXPORT_RECORDS = 'Export records'
export const EXPORTING = 'Exporting…'
export const DELETE_RECORDS = 'Delete records…'
export const EXPORT_FIRST = 'Export the records first.'
export const EXPORT_FAILED = 'The export failed, so no file was made.'

export const DELETE_TITLE = 'Delete this module’s records?'
export const DELETE_WILL = 'This deletes every record this module keeps in this workspace. It cannot be undone.'
export const DELETE_WILL_NOT =
  'It does not delete the audit log, and it does not delete a record the module still has to keep. Those stay, and you are told how many.'
export const DELETE_CONFIRM = 'Delete the records'
export const CANCEL = 'Cancel'

export function exportDoneSentence(count: number, fileName: string): string {
  return `Exported ${count} ${count === 1 ? 'record' : 'records'} to ${fileName}.`
}

/** The export stopped part-way: the reason, and that no file was made. */
export function exportFailedSentence(reason: string): string {
  return `${EXPORT_FAILED} ${reason}`
}

/** What a finished delete tells, in one sentence. */
export function deleteDoneSentence(deleted: number, kept: number): string {
  const removed = `Deleted ${deleted} ${deleted === 1 ? 'record' : 'records'}`
  if (kept === 0) return `${removed}.`
  return `${removed}. ${kept} ${kept === 1 ? 'was' : 'were'} kept because the module still has to keep ${kept === 1 ? 'it' : 'them'}.`
}

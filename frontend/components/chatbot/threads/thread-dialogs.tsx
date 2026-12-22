'use client'

/** PRD-315 5.1: the two dialogs behind every chat's menu: a new name, and the question before a delete. */
import { type FormEvent, useState } from 'react'
import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import type { ThreadActions } from './use-thread-actions'

/** The longest name the backend keeps (api/chat_models.py TITLE_MAX_CHARS). */
export const CHAT_TITLE_MAX = 255
export const RENAME_FAILED = 'The chat could not be renamed. Try again.'

interface RenameFormProps {
  readonly title: string
  readonly onRename: (title: string) => Promise<void>
  readonly onClose: () => void
}

/** Mounted with the dialog, so it starts from the chat's name each time. A refusal keeps it open and says so. */
function RenameForm({ title, onRename, onClose }: RenameFormProps) {
  const [value, setValue] = useState(title)
  const [saving, setSaving] = useState(false)
  const [failed, setFailed] = useState(false)
  const name = value.trim()

  const save = async (event: FormEvent) => {
    event.preventDefault()
    if (!name || saving) return
    setSaving(true)
    setFailed(false)
    try {
      await onRename(name)
      onClose()
    } catch (error) {
      console.error('[threads] the chat could not be renamed:', error)
      setFailed(true)
    } finally {
      setSaving(false)
    }
  }

  return (
    <form className="space-y-2" onSubmit={save}>
      <Label htmlFor="chat-rename-title">Name</Label>
      <Input id="chat-rename-title" value={value} maxLength={CHAT_TITLE_MAX} onChange={(event) => setValue(event.target.value)} />
      {failed && <p role="alert" className="text-sm text-destructive">{RENAME_FAILED}</p>}
      <DialogFooter>
        <Button type="button" variant="outline" onClick={onClose}>Cancel</Button>
        <Button type="submit" disabled={!name || saving}>{saving ? 'Saving…' : 'Rename'}</Button>
      </DialogFooter>
    </form>
  )
}

export function ThreadDialogs({ actions }: { readonly actions: ThreadActions }) {
  const { asked, open, close, rename, remove } = actions
  const title = asked?.thread.title ?? ''
  return (
    <>
      <Dialog open={open && asked?.what === 'rename'} onOpenChange={(next) => !next && close()}>
        <DialogContent size="sm">
          <DialogHeader>
            <DialogTitle>Rename the chat</DialogTitle>
            <DialogDescription>This is the name you see in your list of chats.</DialogDescription>
          </DialogHeader>
          <RenameForm title={title} onRename={rename} onClose={close} />
        </DialogContent>
      </Dialog>
      <DeleteConfirmation
        open={open && asked?.what === 'delete'}
        onOpenChange={(next) => !next && close()}
        title="Delete this chat?"
        description={`This deletes “${title}” and all its messages. This cannot be undone.`}
        confirmLabel="Delete"
        onConfirm={remove}
      />
    </>
  )
}

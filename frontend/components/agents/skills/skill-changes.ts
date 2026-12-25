/**
 * What saving an edited skill sends. A description, category or tag list can be changed in two places: the
 * form's field, and the block between the `---` lines at the top of SKILL.md. The server puts a field that is
 * sent before the file's, so a field the person left alone is not sent once they changed it in the file.
 * Otherwise what the form shows is sent, and a field the person emptied is sent empty, not left out.
 */
import type { UpdateSkillPayload, WorkspaceSkillContent } from '@/hooks/use-skills-api'

export interface SkillForm {
  readonly content: string
  readonly description: string
  readonly category: string
  /** The tags field as typed, separated by commas. */
  readonly tagsText: string
}

const FRONTMATTER = /^---\s*\n([\s\S]*?)\n---\s*\n/
const LIST_BLOCK = /^[^\n]*:\s*\[|\n\s*-/
const TOP_LEVEL_KEY = /^[^\s#-]/

/** The lines that set `key` at the top of SKILL.md, its value's following lines included; '' when nothing does. */
export function frontmatterBlock(content: string, key: string): string {
  const lines = FRONTMATTER.exec(content.replace(/\r\n/g, '\n'))?.[1].split('\n') ?? []
  const start = lines.findIndex((line) => line.startsWith(`${key}:`))
  if (start === -1) return ''
  const length = lines.slice(start + 1).findIndex((line) => TOP_LEVEL_KEY.test(line))
  return lines.slice(start, length === -1 ? undefined : start + 1 + length).join('\n').trimEnd()
}

/** Tags as the form's field shows them, and back. */
export const tagsAsText = (tags: readonly string[] | null | undefined) => (tags ?? []).join(', ')
export const tagsFromText = (text: string) => text.split(',').map((tag) => tag.trim()).filter(Boolean)

/** The tags to send, or undefined when the file's own are to be taken. */
function tagChange(loaded: WorkspaceSkillContent, form: SkillForm): string[] | undefined {
  const typed = tagsFromText(form.tagsText)
  if (tagsAsText(typed) !== tagsAsText(tagsFromText(tagsAsText(loaded.tags)))) return typed
  const inFile = frontmatterBlock(form.content, 'tags')
  // Tags written in the file as anything but a list could not be stored as tags, so the skill's own are kept.
  const fileHasNewTags = LIST_BLOCK.test(inFile) && inFile !== frontmatterBlock(loaded.content ?? '', 'tags')
  return fileHasNewTags ? undefined : [...(loaded.tags ?? [])]
}

/** The update for a skill that was loaded as `loaded` and is now in the form as `form`. */
export function skillChanges(loaded: WorkspaceSkillContent, form: SkillForm): UpdateSkillPayload {
  const changedInFile = (key: string) => frontmatterBlock(form.content, key) !== frontmatterBlock(loaded.content ?? '', key)
  const text = (key: 'description' | 'category') => {
    const shown = form[key].trim()
    const touched = shown !== (loaded[key] ?? '').trim()
    return !touched && changedInFile(key) ? undefined : shown
  }
  return {
    content: form.content,
    description: text('description'),
    category: text('category'),
    tags: tagChange(loaded, form),
  }
}

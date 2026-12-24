/**
 * The blog editor's form: one state object for the post's editable fields, filled
 * from the post being edited, and the payload Save sends.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { BlogPost } from '@/hooks/use-blogs-api'

export interface BlogPostForm {
  title: string
  content: string
  excerpt: string
  coverImageUrl: string
  category: string
  tagsInput: string
  seoTitle: string
  seoDescription: string
}

export type SetBlogPostField = <K extends keyof BlogPostForm>(key: K, value: BlogPostForm[K]) => void

export const EMPTY_BLOG_POST_FORM: BlogPostForm = {
  title: '',
  content: '',
  excerpt: '',
  coverImageUrl: '',
  category: '',
  tagsInput: '',
  seoTitle: '',
  seoDescription: '',
}

export function formFromPost(post: BlogPost): BlogPostForm {
  return {
    title: post.title || '',
    content: post.content || '',
    excerpt: post.excerpt || '',
    coverImageUrl: post.cover_image_url || '',
    category: post.category || '',
    tagsInput: (post.tags || []).join(', '),
    seoTitle: post.seo_title || '',
    seoDescription: post.seo_description || '',
  }
}

export function parseTags(tagsInput: string): string[] {
  return tagsInput.split(',').map((t) => t.trim()).filter(Boolean)
}

const FIELDS = Object.keys(EMPTY_BLOG_POST_FORM) as (keyof BlogPostForm)[]

function sameValue(key: keyof BlogPostForm, a: string, b: string): boolean {
  if (key === 'tagsInput') return parseTags(a).join() === parseTags(b).join()
  return a.trim() === b.trim()
}

/** True when saving the form would change nothing: spaces around a value are not saved, so they do not count. */
export function formMatchesPost(form: BlogPostForm, post: BlogPost): boolean {
  const saved = formFromPost(post)
  return FIELDS.every((key) => sameValue(key, form[key], saved[key]))
}

/**
 * The form after the server's copy went from `before` to `now`: a field the person changed stays as
 * typed, the others follow. A field that says what `before` says is saved, however it is spaced.
 */
export function keepEdits(form: BlogPostForm, before: BlogPostForm, now: BlogPostForm): BlogPostForm {
  const follows = (key: keyof BlogPostForm) => sameValue(key, form[key], before[key]) && !sameValue(key, before[key], now[key])
  return FIELDS.reduce((kept, key) => (follows(key) ? { ...kept, [key]: now[key] } : kept), form)
}

function postData<Empty extends null | undefined>(form: BlogPostForm, empty: Empty) {
  return {
    title: form.title.trim(),
    content: form.content.trim(),
    excerpt: form.excerpt.trim() || empty,
    cover_image_url: form.coverImageUrl.trim() || empty,
    category: form.category.trim() || empty,
    tags: parseTags(form.tagsInput),
    seo_title: form.seoTitle.trim() || empty,
    seo_description: form.seoDescription.trim() || empty,
  }
}

/** What a new post sends: trimmed text, and no key at all for an empty optional field. */
export function postDataFromForm(form: BlogPostForm) {
  return postData(form, undefined)
}

/** What an edit sends: an emptied optional field goes as null, because the server keeps a field that is left out. */
export function postEditsFromForm(form: BlogPostForm) {
  return postData(form, null)
}

export function useBlogPostForm(existingPost: BlogPost | undefined, isEditMode: boolean) {
  const [form, setForm] = useState<BlogPostForm>(EMPTY_BLOG_POST_FORM)
  // The post as the form last took it in: the same post read again must not undo what was typed since.
  const taken = useRef<BlogPost | null>(null)

  useEffect(() => {
    if (!existingPost || !isEditMode) return
    const before = taken.current
    taken.current = existingPost
    const now = formFromPost(existingPost)
    setForm((current) => (before?.id === existingPost.id ? keepEdits(current, formFromPost(before), now) : now))
  }, [existingPost, isEditMode])

  const setField = useCallback<SetBlogPostField>((key, value) => {
    setForm((prev) => ({ ...prev, [key]: value }))
  }, [])

  const tags = useMemo(() => parseTags(form.tagsInput), [form.tagsInput])

  return { form, setField, tags }
}

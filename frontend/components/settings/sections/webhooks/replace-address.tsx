"use client";

/**
 * PRD-293 US-409 (D22) — Replace address, at the foot of the Webhooks side column, for a person who may manage
 * the workspace. Its confirm says, from the preview, what happens to each channel that receives at the address
 * (Automatos gives it the new address, or the one step the person takes), any other holder the workspace's
 * settings name, and what Automatos cannot know of; it asks once, with the box to tick. The preview is read each
 * time the confirm opens, and the confirm's button waits until it answers; a preview that did not load closes the
 * confirm and says why, with Retry, which reads it again. After a replace the answer takes its place until Done.
 */
import { OUTLINE_BUTTON } from "@/components/settings/parts/chips";
import type { ConfirmWords } from "@/components/settings/parts/confirm-with-tick";
import { DangerAction } from "@/components/settings/parts/danger-action";
import { SideCard } from "@/components/settings/parts/section-frame";
import { RETRY } from "@/components/shared/page/page-copy";
import { Button } from "@/components/ui/button";
import type { WebhookAddressPreview } from "@/lib/settings/webhook-address";
import {
  REPLACE_ACTION, REPLACE_CONFIRM, REPLACE_CONFIRM_TITLE, REPLACE_INTRO, REPLACE_LINE, REPLACE_NOTHING_CONNECTED,
  REPLACE_READING, REPLACE_TICK, REPLACE_TITLE, channelLine, sharedLine,
} from "./copy";
import { ReplaceResultCard } from "./replace-result";
import { useReplaceAddress, type ReplaceAddressOptions } from "./use-replace-address";

/** Each line once, in first-seen order; a line several channels share carries their count. */
function countedLines(lines: readonly string[]): string[] {
  const counts = lines.reduce((seen, line) => seen.set(line, (seen.get(line) ?? 0) + 1), new Map<string, number>());
  return Array.from(counts).map(([line, count]) => (count > 1 ? sharedLine(line, count) : line));
}

function confirmWords(preview: WebhookAddressPreview): ConfirmWords {
  const channels = preview.channels.map((channel) => channelLine(channel.name, channel.re_registers ? null : channel.step));
  const lines = countedLines([...channels, ...preview.elsewhere]);
  return {
    title: REPLACE_CONFIRM_TITLE,
    intro: REPLACE_INTRO,
    changes: lines.length > 0 ? lines : [REPLACE_NOTHING_CONNECTED],
    note: preview.outside || undefined,
    tickLabel: REPLACE_TICK,
    confirmLabel: REPLACE_CONFIRM,
  };
}

/** The confirm while the preview is read: it lists nothing yet and its button waits. */
const READING_WORDS: ConfirmWords = {
  title: REPLACE_CONFIRM_TITLE,
  intro: REPLACE_READING,
  changes: [],
  tickLabel: REPLACE_TICK,
  confirmLabel: REPLACE_CONFIRM,
};

function PreviewFailed({ message, onRetry }: { readonly message: string; readonly onRetry: () => void }) {
  return (
    <SideCard title={REPLACE_TITLE} testId="webhook-replace-failed">
      <p role="alert" className="m-0 text-[13px] leading-normal text-destructive">{message}</p>
      <div className="flex">
        <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={onRetry}>{RETRY}</Button>
      </div>
    </SideCard>
  );
}

export function ReplaceAddress(props: ReplaceAddressOptions) {
  const { preview, readPreview, result, run, done } = useReplaceAddress(props);
  if (result) return <ReplaceResultCard result={result} onDone={done} />;
  if (preview.phase === "failed") return <PreviewFailed message={preview.message} onRetry={readPreview} />;
  const ready = preview.phase === "ready" ? preview.preview : null;
  const reading = preview.phase === "loading";
  return (
    <DangerAction
      title={REPLACE_TITLE}
      description={reading ? REPLACE_READING : REPLACE_LINE}
      actionLabel={REPLACE_ACTION}
      confirm={ready ? confirmWords(ready) : READING_WORDS}
      onConfirm={run}
      onOpen={readPreview}
      waiting={!ready}
      disabled={reading}
      testId="webhook-replace"
    />
  );
}

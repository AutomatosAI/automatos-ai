"use client";

/**
 * PRD-293 US-409 — the main column of Settings → API keys: one card listing the workspace's keys, or saying there
 * is none yet (and, for a person who may make one, where the Create button is). A list that failed to read never
 * reaches here: the frame shows the failed card instead, so a failed list never looks empty. A long list shows its
 * first keys, then Show more (PRD-315 1.16).
 */
import type { SdkApiKey } from "@/components/settings/api-keys/api-key-types";
import { SettingsCard } from "@/components/settings/parts/settings-card";
import { ShowMore, useFirstRows } from "@/components/settings/parts/show-more";
import { EMPTY_LINE, EMPTY_TITLE, EMPTY_WHERE, KEYS_LINE, KEYS_TITLE } from "./copy";
import { KeyRow } from "./key-row";

function NoKeys({ readOnly }: { readonly readOnly: boolean }) {
  return (
    <div className="flex flex-col gap-1 py-6" data-testid="api-keys-empty">
      <p className="m-0 text-sm font-medium text-foreground">{EMPTY_TITLE}</p>
      <p className="m-0 text-[13px] leading-normal text-muted-foreground">{EMPTY_LINE}</p>
      {!readOnly && <p className="m-0 text-[13px] leading-normal text-muted-foreground">{EMPTY_WHERE}</p>}
    </div>
  );
}

export interface KeyListCardProps {
  readonly keys: readonly SdkApiKey[];
  readonly readOnly: boolean;
  readonly onEditModels: (key: SdkApiKey) => void;
  readonly onRevoked: () => Promise<void>;
}

export function KeyListCard({ keys, readOnly, onEditModels, onRevoked }: KeyListCardProps) {
  const list = useFirstRows(keys);
  return (
    <SettingsCard alwaysOpen title={KEYS_TITLE} description={KEYS_LINE} testId="api-keys-list">
      {keys.length === 0 ? (
        <NoKeys readOnly={readOnly} />
      ) : (
        list.shown.map((key) => (
          <KeyRow key={key.id} apiKey={key} readOnly={readOnly} onEditModels={onEditModels} onRevoked={onRevoked} />
        ))
      )}
      <ShowMore list={list} testId="api-keys-more" />
    </SettingsCard>
  );
}

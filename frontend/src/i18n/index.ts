import { useMemo } from "react";
import { type Language, useUi } from "../store";
import { de, type Texts } from "./de";
import { en } from "./en";

const TEXTS: Record<Language, Texts> = { de, en };

export const useT = (): Texts => TEXTS[useUi((s) => s.language)];

export interface Format {
  /** Fixed number of digits; "–" for a value that is not known. */
  num: (value: number | null | undefined, digits?: number) => string;
  percent: (share: number | null | undefined, digits?: number) => string;
  duration: (seconds: number | null | undefined) => string;
  p: (value: number) => string;
}

export function makeFormat(language: Language): Format {
  const num = (value: number | null | undefined, digits = 0): string =>
    value === null || value === undefined || !Number.isFinite(value)
      ? "–"
      : new Intl.NumberFormat(language, { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(value);
  return {
    num,
    percent: (share, digits = 0) => (share === null || share === undefined ? "–" : `${num(100 * share, digits)} %`),
    duration: (seconds) => {
      if (seconds === null || seconds === undefined) return "–";
      const s = Math.max(0, Math.floor(seconds));
      return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
    },
    p: (value) => (value < 0.001 ? `< ${num(0.001, 3)}` : num(value, 3)),
  };
}

export function useFormat(): Format {
  const language = useUi((s) => s.language);
  return useMemo(() => makeFormat(language), [language]);
}

/** The server sends both languages; pick the reader's. */
export function useLocal() {
  const language = useUi((s) => s.language);
  return <K extends string>(item: { [P in `${K}_${Language}`]?: string | null }, key: K): string =>
    (item as Record<string, string | null | undefined>)[`${key}_${language}`] ?? "";
}

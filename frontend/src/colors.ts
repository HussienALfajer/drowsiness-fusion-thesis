import { useUi, type Theme } from "./store";

/** Colours for ECharts, which cannot read CSS variables. Same values as
 * `styles.css`; the hues are explained in DESIGN.md. */
export interface Tokens {
  panel: string;
  line: string;
  ink: string;
  soft: string;
  raised: string;
  fusers: Record<string, string>;
  features: string[];
  blue: string;
  orange: string;
  /** Sequential ramp, low to high, readable on the panel. */
  ramp: string[];
}

export const TOKENS: Record<Theme, Tokens> = {
  dark: {
    panel: "#141a21",
    line: "#2b3540",
    ink: "#e8edf2",
    soft: "#9fadbb",
    raised: "#1d252e",
    fusers: {
      linear: "#3f8ff0",
      power: "#e8692a",
      decorrelated: "#12a886",
      fuzzy: "#c98a00",
      bayes: "#d9689a",
      evidential: "#3f9a35",
      baseline: "#9fadbb",
    },
    features: ["#3f8ff0", "#e8692a", "#12a886", "#c98a00", "#d9689a", "#3f9a35"],
    blue: "#3f8ff0",
    orange: "#e8692a",
    ramp: ["#17283d", "#1f4a7a", "#2f74bd", "#6da9e8", "#c5def8"],
  },
  light: {
    panel: "#ffffff",
    line: "#d3dae1",
    ink: "#17202a",
    soft: "#51606f",
    raised: "#eaeef2",
    fusers: {
      linear: "#257de0",
      power: "#f47230",
      decorrelated: "#00b894",
      fuzzy: "#f2a600",
      bayes: "#ee7fac",
      evidential: "#008a17",
      baseline: "#51606f",
    },
    features: ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"],
    blue: "#257de0",
    orange: "#f47230",
    ramp: ["#e6f0fc", "#b7d3f6", "#6da9e8", "#257de0", "#0d3f7a"],
  },
};

export const useTokens = (): Tokens => TOKENS[useUi((s) => s.theme)];

export const FUSERS = ["linear", "power", "decorrelated", "fuzzy", "bayes", "evidential"] as const;
export const FEATURES = ["perclos", "long_closure", "blink_duration", "yawn", "head_drop", "blink_rate"] as const;

/** "fuzzy_tuned" -> ["fuzzy", true] */
export const splitSystem = (name: string): [string, boolean] => [name.replace(/_tuned$/, ""), name.endsWith("_tuned")];

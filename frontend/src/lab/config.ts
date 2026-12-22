import type { Schemas } from "../api/client";

export type FuserInfo = Schemas["FuserInfoModel"];
export type FusersResponse = Schemas["FusersResponse"];

export interface LabState {
  type: string;
  params: Record<string, number | string | boolean>;
  weights: Record<string, number>;
  windows: Record<string, number>;
  normaliser: "anchors" | "zscore" | "percentile";
  smoothing: "none" | "ema" | "median";
  seconds: number;
  yellow: number;
  red: number;
  hysteresis: number;
}

export function defaults(catalogue: FusersResponse, type: string): LabState {
  const info = catalogue.fusers.find((f) => f.type === type && f.available) ?? catalogue.fusers[0];
  return {
    type: info?.type ?? "linear",
    params: Object.fromEntries((info?.params ?? []).map((p) => [p.name, p.default])),
    weights: Object.fromEntries(catalogue.features.map((f) => [f.name, f.weight])),
    windows: Object.fromEntries(catalogue.windows.map((w) => [w.name, w.default])),
    normaliser: "anchors",
    smoothing: "none",
    seconds: 5,
    yellow: catalogue.yellow_from,
    red: catalogue.red_from,
    hysteresis: catalogue.hysteresis,
  };
}

/** Moving one limit past the other pushes the other one along. */
export function withLevels(state: LabState, change: { yellow?: number; red?: number }): LabState {
  const yellow = change.yellow ?? Math.min(state.yellow, (change.red ?? state.red) - 1);
  const red = change.red ?? Math.max(state.red, yellow + 1);
  return { ...state, yellow, red };
}

export function toRequest(state: LabState, dataset: string, recording: string) {
  return {
    dataset,
    recording,
    step_s: 0.5,
    windows: state.windows,
    fuser: {
      type: state.type,
      params: state.params,
      weights: state.weights,
      normaliser: { kind: state.normaliser },
      smoothing: { kind: state.smoothing, seconds: state.smoothing === "none" ? 0 : state.seconds },
      levels: { yellow_from: state.yellow, red_from: state.red, hysteresis: state.hysteresis },
    },
  };
}

export const usable = (state: LabState): boolean => Object.values(state.weights).some((w) => w > 0);

import { describe, expect, it } from "vitest";
import { nearest, records } from "../api/client";
import { splitSystem, TOKENS } from "../colors";
import { makeFormat } from "../i18n";
import { de } from "../i18n/de";
import { en } from "../i18n/en";
import { defaults, toRequest, usable, withLevels } from "../lab/config";
import { decode, type LiveTick } from "../live/protocol";
import { extend } from "../live/useLive";
import { scale } from "../pages/Evaluation";
import { catalogue } from "./helpers";

const tick = (number: number, t: number) => ({ number, t }) as LiveTick;

describe("live protocol", () => {
  it("splits header and image", async () => {
    const head = new TextEncoder().encode(JSON.stringify({ seq: 7, source: "Größe" }));
    const data = new Uint8Array(4 + head.length + 3);
    new DataView(data.buffer).setUint32(0, head.length);
    data.set(head, 4);
    data.set([1, 2, 3], 4 + head.length);
    const { message, jpeg } = decode(data.buffer);
    expect(message.seq).toBe(7);
    expect(message.source).toBe("Größe");
    expect(jpeg?.size).toBe(3);
    expect(decode(data.buffer.slice(0, 4 + head.length)).jpeg).toBeNull();
  });

  it("keeps five minutes, ignores repeats and starts anew with a new measurement", () => {
    let h: LiveTick[] = [];
    for (let i = 1; i <= 700; i++) h = extend(h, tick(i, i / 2));
    expect(h[0]?.t).toBe(50);
    expect(extend(h, tick(700, 350))).toBe(h);
    expect(extend(h, tick(1, 0))).toHaveLength(1);
  });
});

describe("numbers", () => {
  it("follow the language and never invent a zero", () => {
    expect(makeFormat("de").num(12.345, 1)).toBe("12,3");
    expect(makeFormat("en").num(12.345, 1)).toBe("12.3");
    expect(makeFormat("de").num(null)).toBe("–");
    expect(makeFormat("de").num(NaN)).toBe("–");
    expect(makeFormat("de").percent(0.4)).toBe("40 %");
    expect(makeFormat("de").duration(125.9)).toBe("2:05");
    expect(makeFormat("de").p(0.0002)).toBe("< 0,001");
  });
});

describe("texts", () => {
  it("have the same keys and placeholders in both languages", () => {
    const shape = (x: unknown): unknown =>
      Array.isArray(x)
        ? x.map(shape)
        : typeof x === "object" && x
          ? Object.fromEntries(Object.entries(x).map(([k, v]) => [k, shape(v)]))
          : typeof x;
    expect(shape(en)).toEqual(shape(de));
  });
});

describe("lab settings", () => {
  const state = defaults(catalogue, "power");
  it("start from the server's defaults", () => {
    expect(state.params).toEqual({ p: 2 });
    expect(state.weights).toEqual({ perclos: 30, yawn: 15 });
    expect(defaults(catalogue, "logistic").type).toBe("linear");
  });
  it("keep yellow below red", () => {
    expect(withLevels(state, { yellow: 80 })).toMatchObject({ yellow: 80, red: 81 });
    expect(withLevels(state, { red: 20 })).toMatchObject({ yellow: 19, red: 20 });
    expect(withLevels(state, { yellow: 40 })).toMatchObject({ yellow: 40, red: 61 });
  });
  it("become a request", () => {
    expect(toRequest(state, "baseline", "x").fuser).toMatchObject({
      type: "power",
      smoothing: { kind: "none", seconds: 0 },
      levels: { yellow_from: 31 },
    });
    expect(usable({ ...state, weights: { perclos: 0, yawn: 0 } })).toBe(false);
  });
});

it("reads tables and system names", () => {
  expect(records({ name: "x", columns: ["a", "b"], rows: [[1, null]] })).toEqual([{ a: 1, b: null }]);
  expect(splitSystem("fuzzy_tuned")).toEqual(["fuzzy", true]);
  const s = scale([{ k: 2 }, { k: 4 }], "k");
  expect([s(2), s(3), s(4)]).toEqual([0, 0.5, 1]);
});

it("keeps text readable on every surface (WCAG AA)", () => {
  const luminance = (hex: string) => {
    const [r, g, b] = [1, 3, 5].map((i) => {
      const v = parseInt(hex.slice(i, i + 2), 16) / 255;
      return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
    }) as [number, number, number];
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  };
  for (const c of Object.values(TOKENS))
    for (const text of [c.ink, c.soft])
      for (const ground of [c.panel, c.raised]) {
        const [a, b] = [luminance(text), luminance(ground)].sort((x, y) => y - x) as [number, number];
        expect((a + 0.05) / (b + 0.05)).toBeGreaterThanOrEqual(4.5);
      }
});

describe("nearest sample", () => {
  it("looks up by time, also after a gap", () => {
    const times = [0, 0.1, 0.2, 2.2, 2.3];
    expect(nearest(times, 0.12)).toBe(1);
    expect(nearest(times, 2.2)).toBe(3);
    expect(nearest(times, 1)).toBeNull();
    expect(nearest(times, 9)).toBeNull();
    expect(nearest([], 0)).toBeNull();
  });
});

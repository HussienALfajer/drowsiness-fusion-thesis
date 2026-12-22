import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";
import type { ReactNode } from "react";
import { MemoryRouter } from "react-router-dom";
import { vi } from "vitest";
import type { Schemas } from "../api/client";

export function show(ui: ReactNode, path = "/") {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}>{ui}</MemoryRouter>
    </QueryClientProvider>,
  );
}

/** Answers by path; an unexpected request fails the test. */
export function serve(routes: Record<string, unknown>) {
  const calls: { path: string; body: unknown }[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (path: string, init?: RequestInit) => {
      calls.push({ path, body: init?.body ? JSON.parse(String(init.body)) : undefined });
      const key = Object.keys(routes).find((r) => path.startsWith(r));
      if (!key) throw new Error(`unexpected request ${path}`);
      const answer = routes[key];
      if (answer instanceof Response) return answer.clone();
      return new Response(JSON.stringify(answer), { status: 200 });
    }),
  );
  return calls;
}

export const catalogue: Schemas["FusersResponse"] = {
  fusers: [
    {
      type: "linear",
      label_de: "Gewichtetes Mittel",
      label_en: "Weighted mean",
      summary_de: "S",
      summary_en: "S",
      params: [],
      needs_reference: false,
      available: true,
    },
    {
      type: "power",
      label_de: "Potenzmittel",
      label_en: "Power mean",
      summary_de: "P",
      summary_en: "P",
      params: [
        {
          name: "p",
          type: "number",
          default: 2,
          min: -5,
          max: 10,
          step: 0.5,
          choices: null,
          label_de: "Exponent p",
          label_en: "Exponent p",
        },
      ],
      needs_reference: false,
      available: true,
    },
    {
      type: "logistic",
      label_de: "Logistische Regression",
      label_en: "Logistic",
      summary_de: "",
      summary_en: "",
      params: [],
      needs_reference: false,
      available: false,
    },
  ],
  features: [
    { name: "perclos", weight: 30, normal: 0.1, severe: 0.4 },
    { name: "yawn", weight: 15, normal: 0, severe: 2 },
  ],
  windows: [{ name: "yawn_s", default: 300, min: 10, max: 600 }],
  normalisers: ["anchors"],
  yellow_from: 31,
  red_from: 61,
  hysteresis: 4,
};

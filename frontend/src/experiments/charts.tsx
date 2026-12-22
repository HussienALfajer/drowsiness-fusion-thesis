import { useQuery } from "@tanstack/react-query";
import { useCallback, useState } from "react";
import { api, asNumber, records, type Schemas, type Table } from "../api/client";
import { FEATURES, type Tokens } from "../colors";
import { axis, base, ChartCard, type Option } from "../components/Chart";
import { Select } from "../components/ui";
import { useFormat, useT } from "../i18n";

type Row = Record<string, number | string | boolean | null>;
const LETTERS: Record<string, string> = {
  P: "perclos",
  L: "long_closure",
  D: "blink_duration",
  G: "yawn",
  K: "head_drop",
  R: "blink_rate",
};

const pick = (rows: Row[], columns: string[]): Pick<Table, "columns" | "rows"> => ({
  columns,
  rows: rows.map((r) => columns.map((c) => r[c] ?? null)),
});

function useAxisNumber() {
  const f = useFormat();
  return (digits: number) => (v: number) => f.num(v, digits);
}

function Subsets({ get }: { get: (name: string) => Table | undefined }) {
  const t = useT();
  const f = useFormat();
  const digits = useAxisNumber();
  const rows = records(get("subsets"))
    .filter((r) => r["rule"] === "linear" && r["comparable"] === true)
    .slice(0, 15)
    .reverse();
  const shap = records(get("shapley")).find((r) => r["rule"] === "linear") ?? {};
  const name = (code: unknown) =>
    String(code)
      .split("")
      .map((l) => t.features[LETTERS[l] ?? ""] ?? l)
      .join(" + ");
  const ranking = (c: Tokens): Option => ({
    ...base(c),
    grid: { left: 64, right: 48, top: 8, bottom: 44 },
    tooltip: {
      ...base(c).tooltip,
      formatter: (p: { dataIndex: number; value: number[] }) =>
        `${name(rows[p.dataIndex]?.["subset"])}<br/>AUC ${f.num(p.value[0], 3)}`,
    },
    xAxis: axis(c, t.experiments.rankingAxis, {
      type: "value",
      min: 0.5,
      max: 1,
      axisLabel: { color: c.soft, formatter: digits(1) },
    }),
    yAxis: axis(c, undefined, {
      type: "category",
      data: rows.map((r) => r["subset"]),
      splitLine: { show: false },
      axisLabel: { color: c.ink, interval: 0 },
    }),
    series: [
      {
        type: "scatter",
        symbolSize: 10,
        itemStyle: { color: c.blue, opacity: 1 },
        label: {
          show: true,
          position: "right",
          color: c.ink,
          formatter: (p: { value: number[] }) => f.num(p.value[0], 2),
        },
        data: rows.map((r, i) => [asNumber(r["separation_auc"]), i]),
      },
    ],
  });
  const shapley = (c: Tokens): Option => ({
    ...base(c),
    grid: { left: 130, right: 48, top: 8, bottom: 44 },
    tooltip: { ...base(c).tooltip, valueFormatter: (v: number) => f.num(v, 3) },
    xAxis: axis(c, t.experiments.shapleyAxis, {
      splitNumber: 3,
      type: "value",
      axisLabel: { color: c.soft, formatter: digits(2) },
    }),
    yAxis: axis(c, undefined, {
      type: "category",
      inverse: true,
      data: FEATURES.map((n) => t.features[n]),
      splitLine: { show: false },
      axisLine: { onZero: false, lineStyle: { color: c.line } },
      axisLabel: { color: c.ink },
    }),
    series: [
      {
        type: "bar",
        barWidth: 14,
        itemStyle: { color: c.blue, opacity: 1 },
        label: { show: true, position: "right", color: c.ink, formatter: (p: { value: number }) => f.num(p.value, 3) },
        data: FEATURES.map((n) => asNumber(shap[n])),
      },
    ],
  });
  return (
    <div className="grid gap-4 xl:grid-cols-2">
      <ChartCard
        title={t.experiments.ranking}
        hint={Object.entries(LETTERS)
          .map(([l, n]) => `${l} ${t.features[n]}`)
          .join(" · ")}
        name="subset-ranking"
        option={ranking}
        height={380}
        table={() =>
          pick([...rows].reverse(), ["subset", "separation_auc", "ordering_tau", "alert_index", "staged_index"])
        }
      />
      <ChartCard
        title={t.experiments.shapley}
        name="shapley"
        option={shapley}
        height={380}
        table={() => ({ columns: [...FEATURES], rows: [FEATURES.map((n) => shap[n] ?? null)] })}
      />
    </div>
  );
}

function Weights({ get }: { get: (name: string) => Table | undefined }) {
  const t = useT();
  const f = useFormat();
  const digits = useAxisNumber();
  const random = records(get("dirichlet"));
  const runs = records(get("weights"));
  const ref = asNumber(runs.find((r) => r["run"] === "literature")?.["separation_auc"]);
  const change = (feature: string, sign: string) =>
    asNumber(runs.find((r) => r["run"] === `oat/${feature}/${sign}`)?.["separation_auc"]) - ref;
  const catalogue = useQuery({ queryKey: ["fusers"], queryFn: () => api<Schemas["FusersResponse"]>("/api/fusers") });
  const total = catalogue.data?.features.reduce((sum, x) => sum + x.weight, 0) ?? 1;
  const literatureWeight = (catalogue.data?.features.find((x) => x.name === "long_closure")?.weight ?? NaN) / total;
  const cloud = (c: Tokens): Option => ({
    ...base(c),
    grid: { left: 52, right: 16, top: 30, bottom: 44 },
    tooltip: {
      ...base(c).tooltip,
      formatter: (p: { value: number[] }) => `${f.num(p.value[0], 2)} · AUC ${f.num(p.value[1], 2)}`,
    },
    xAxis: axis(c, t.experiments.dirichletAxisX, {
      type: "value",
      min: 0,
      axisLabel: { color: c.soft, formatter: digits(1) },
    }),
    yAxis: axis(c, "AUC", {
      type: "value",
      min: 0.3,
      max: 1,
      nameGap: 34,
      axisLabel: { color: c.soft, formatter: digits(1) },
    }),
    series: [
      {
        type: "scatter",
        name: t.experiments.random,
        symbolSize: 4,
        itemStyle: { color: c.blue, opacity: 0.35 },
        data: random.map((r) => [asNumber(r["long_closure"]), asNumber(r["separation_auc"])]),
      },
      {
        type: "scatter",
        name: t.experiments.literature,
        symbolSize: 13,
        symbol: "diamond",
        itemStyle: { color: c.orange, borderColor: c.panel, borderWidth: 1.5 },
        data: [[literatureWeight, ref]],
      },
    ],
  });
  const tornado = (c: Tokens): Option => ({
    ...base(c),
    grid: { left: 130, right: 16, top: 30, bottom: 44 },
    tooltip: {
      ...base(c).tooltip,
      trigger: "axis",
      axisPointer: { type: "shadow" },
      valueFormatter: (v: number) => f.num(v, 3),
    },
    xAxis: axis(c, t.experiments.oatAxis, {
      splitNumber: 3,
      type: "value",
      axisLabel: { color: c.soft, formatter: digits(2) },
    }),
    yAxis: axis(c, undefined, {
      type: "category",
      inverse: true,
      data: FEATURES.map((n) => t.features[n]),
      splitLine: { show: false },
      axisLine: { onZero: false, lineStyle: { color: c.line } },
      axisLabel: { color: c.ink },
    }),
    series: (["minus", "plus"] as const).map((sign) => ({
      type: "bar",
      barWidth: 9,
      barGap: "20%",
      name: sign === "minus" ? t.experiments.oatMinus : t.experiments.oatPlus,
      itemStyle: { color: sign === "minus" ? c.orange : c.blue },
      data: FEATURES.map((n) => change(n, sign)),
    })),
  });
  return (
    <div className="grid gap-4 xl:grid-cols-2">
      <ChartCard
        title={t.experiments.dirichlet}
        name="random-weightings"
        option={cloud}
        height={340}
        table={() => pick(random, [...FEATURES, "separation_auc", "ordering_tau"])}
      />
      <ChartCard
        title={t.experiments.oat}
        name="weight-changes"
        option={tornado}
        height={340}
        table={() => ({
          columns: [t.lab.weights, t.experiments.oatMinus, t.experiments.oatPlus],
          rows: FEATURES.map((n) => [t.features[n] ?? n, change(n, "minus"), change(n, "plus")]),
        })}
      />
    </div>
  );
}

function Windows({
  results,
  get,
}: {
  results: Schemas["ExperimentResults"];
  get: (name: string) => Table | undefined;
}) {
  const t = useT();
  const f = useFormat();
  const perclos = results.config["perclos_s"] as number[];
  const blink = results.config["blink_s"] as number[];
  const event = results.config["event_s"] as number[];
  const auc = new Map(records(get("windows")).map((r) => [String(r["run"]), asNumber(r["separation_auc"])]));
  const cells = perclos.flatMap((p, y) =>
    event.map((e, x) => [
      x,
      y,
      blink.reduce((sum, b) => sum + (auc.get(`grid/fixed/${p}/${b}/${e}`) ?? NaN), 0) / blink.length,
    ]),
  );
  const values = cells.map((c) => c[2] ?? NaN);
  const bottom = Math.floor(20 * Math.min(...values)) / 20;
  const top = Math.ceil(20 * Math.max(...values)) / 20;
  const smooth = [...auc].filter(([run]) => /^(ema|median)\//.test(run));
  const map = (c: Tokens): Option => ({
    ...base(c),
    grid: { left: 60, right: 90, top: 8, bottom: 44 },
    tooltip: { ...base(c).tooltip, formatter: (p: { value: number[] }) => `AUC ${f.num(p.value[2], 3)}` },
    xAxis: axis(c, t.experiments.closureWindow, { type: "category", data: event }),
    yAxis: axis(c, t.experiments.perclosWindow, { type: "category", data: perclos, nameGap: 38 }),
    visualMap: {
      min: bottom,
      max: top,
      orient: "vertical",
      right: 0,
      top: "middle",
      inRange: { color: c.ramp },
      textStyle: { color: c.soft },
      precision: 2,
      text: [f.num(top, 2), f.num(bottom, 2)],
    },
    series: [
      {
        type: "heatmap",
        // Dark digits on light cells and the other way round, in both themes.
        data: cells.map((v) => {
          const share = ((v[2] ?? 0) - bottom) / (top - bottom);
          const light = c.panel === "#ffffff" ? share < 0.6 : share > 0.6;
          return { value: v, label: { color: light ? "#10161d" : "#ffffff" } };
        }),
        itemStyle: { borderColor: c.panel, borderWidth: 2 },
        label: {
          show: true,
          formatter: (p: { value: number[] }) => f.num(p.value[2], 2),
        },
      },
    ],
  });
  const label = (run: string) => {
    const [kind = "", seconds = ""] = run.split("/");
    return `${t.lab.smoothings[kind] ?? kind}, ${seconds} s`;
  };
  const baseline = auc.get("baseline") ?? NaN;
  const bars = (c: Tokens): Option => ({
    ...base(c),
    grid: { left: 124, right: 48, top: 8, bottom: 44 },
    tooltip: { ...base(c).tooltip, valueFormatter: (v: number) => f.num(v, 3) },
    xAxis: axis(c, "AUC", { type: "value", min: 0.6, max: 0.9 }),
    yAxis: axis(c, undefined, {
      type: "category",
      inverse: true,
      data: smooth.map(([run]) => label(run)),
      splitLine: { show: false },
      axisLabel: { color: c.ink, interval: 0 },
    }),
    series: [
      {
        type: "scatter",
        symbolSize: 11,
        itemStyle: { color: c.blue, opacity: 1 },
        label: {
          show: true,
          position: "left",
          color: c.ink,
          formatter: (p: { value: number[] }) => f.num(p.value[0], 2),
        },
        data: smooth.map(([, v], i) => [v, i]),
        markLine: {
          silent: true,
          symbol: "none",
          lineStyle: { color: c.soft, type: "dashed" },
          label: { show: false },
          data: [{ xAxis: baseline }],
        },
      },
    ],
  });
  return (
    <div className="grid gap-4 xl:grid-cols-2">
      <ChartCard
        title={t.experiments.windowMap}
        hint={t.experiments.windowMapHint}
        name="window-map"
        option={map}
        height={320}
        table={() => ({
          columns: [t.experiments.perclosWindow, t.experiments.closureWindow, "AUC"],
          rows: cells.map(([x, y, v]) => [perclos[y ?? 0] ?? null, event[x ?? 0] ?? null, v ?? null]),
        })}
      />
      <ChartCard
        title={t.lab.smoothing}
        hint={`${t.lab.baseline}: AUC ${f.num(baseline, 2)}`}
        name="smoothing"
        option={bars}
        height={320}
        table={() => ({ columns: [t.lab.smoothing, "AUC"], rows: smooth.map(([k, v]) => [k, v]) })}
      />
    </div>
  );
}

function Sobol({ get }: { get: (name: string) => Table | undefined }) {
  const t = useT();
  const f = useFormat();
  const digits = useAxisNumber();
  const all = records(get("sobol"));
  const outputs = [...new Set(all.map((r) => String(r["output"])))];
  const [output, setOutput] = useState(outputs[0] ?? "");
  const rows = all.filter((r) => r["output"] === output).sort((a, b) => asNumber(b["ST"]) - asNumber(a["ST"]));
  const label = (input: string) =>
    input.startsWith("w_")
      ? `${t.lab.weights}: ${t.features[input.slice(2)]}`
      : input === "ema_s"
        ? t.lab.smoothing
        : `${t.lab.windows.replace(/ in s$/, "")}: ${t.windows[input] ?? input}`;
  const option = (c: Tokens): Option => ({
    ...base(c),
    grid: { left: 210, right: 16, top: 30, bottom: 44 },
    tooltip: {
      ...base(c).tooltip,
      trigger: "axis",
      axisPointer: { type: "shadow" },
      valueFormatter: (v: number) => f.num(v, 2),
    },
    xAxis: axis(c, t.experiments.sobolAxis, {
      type: "value",
      min: 0,
      axisLabel: { color: c.soft, formatter: digits(1) },
    }),
    yAxis: axis(c, undefined, {
      type: "category",
      inverse: true,
      data: rows.map((r) => label(String(r["input"]))),
      splitLine: { show: false },
      axisLabel: { color: c.ink },
    }),
    series: [
      ["S1", t.experiments.sobolMain, c.blue],
      ["ST", t.experiments.sobolTotal, c.orange],
    ].map(([key, name, color]) => ({
      type: "bar",
      barWidth: 8,
      barGap: "15%",
      name,
      itemStyle: { color },
      data: rows.map((r) => Math.max(0, asNumber(r[key ?? ""]))),
    })),
  });
  return (
    <ChartCard
      title={t.experiments.sobol}
      name={`sobol-${output}`}
      option={option}
      height={460}
      aside={
        <Select
          label={t.experiments.output}
          value={output}
          onChange={setOutput}
          options={outputs.map((o) => ({ value: o, label: t.experiments.outputs[o] ?? o }))}
        />
      }
      table={() => pick(rows, ["input", "S1", "S1_lo", "S1_hi", "ST", "ST_lo", "ST_hi"])}
    />
  );
}

/** Interactive charts of the PLAN-04 experiments; the others are shown by
 * their figures, tables and the evaluation page. */
export function ExperimentCharts({ results }: { results: Schemas["ExperimentResults"] }) {
  const get = useCallback((name: string) => results.tables.find((x) => x.name === name), [results]);
  switch (results.info.kind) {
    case "subsets":
      return <Subsets get={get} />;
    case "weights":
      return <Weights get={get} />;
    case "windows":
      return <Windows results={results} get={get} />;
    case "sensitivity":
      return <Sobol get={get} />;
    default:
      return null;
  }
}

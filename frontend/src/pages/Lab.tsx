import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { RotateCcw } from "lucide-react";
import { type ReactNode, useCallback, useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { api, post, q, type Schemas } from "../api/client";
import { FEATURES, type Tokens } from "../colors";
import { axis, base, ChartCard, limits, localNumber, type Option } from "../components/Chart";
import { Button, Card, Failure, Loading, Notice, PageTitle, Select, Slider, Stat } from "../components/ui";
import { useFormat, useLocal, useT } from "../i18n";
import { defaults, type FusersResponse, type LabState, toRequest, usable, withLevels } from "../lab/config";

function useDebounced<T>(value: T, ms: number): T {
  const [late, setLate] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setLate(value), ms);
    return () => clearTimeout(timer);
  }, [value, ms]);
  return late;
}

function Group({
  title,
  hint,
  children,
  open = false,
}: {
  title: string;
  hint?: string;
  children: ReactNode;
  open?: boolean;
}) {
  return (
    <details open={open} className="border-line border-t py-3 first:border-0 first:pt-0">
      <summary className="cursor-pointer font-medium">{title}</summary>
      {hint && <p className="text-soft mt-1 text-xs">{hint}</p>}
      <div className="mt-3 space-y-2">{children}</div>
    </details>
  );
}

function Controls({
  catalogue,
  state,
  set,
}: {
  catalogue: FusersResponse;
  state: LabState;
  set: (s: LabState) => void;
}) {
  const t = useT();
  const local = useLocal();
  const info = catalogue.fusers.find((f) => f.type === state.type);
  return (
    <>
      <p className="text-soft mb-3 text-sm">{info && local(info, "summary")}</p>
      {info && info.params.length > 0 && (
        <Group title={t.lab.parameters} open>
          {info.params.map((p) => {
            const value = state.params[p.name] ?? p.default;
            const change = (v: number | string | boolean) =>
              set({ ...state, params: { ...state.params, [p.name]: v } });
            if (p.type === "choice")
              return (
                <Select
                  key={p.name}
                  label={local(p, "label")}
                  value={String(value)}
                  onChange={change}
                  options={(p.choices ?? []).map((c) => ({ value: c, label: t.lab.choices[c] ?? c }))}
                />
              );
            if (p.type === "boolean")
              return (
                <label key={p.name} className="flex items-center gap-2 text-sm">
                  <input type="checkbox" checked={Boolean(value)} onChange={(e) => change(e.target.checked)} />
                  {local(p, "label")}
                </label>
              );
            return (
              <Slider
                key={p.name}
                label={local(p, "label")}
                value={Number(value)}
                min={p.min ?? 0}
                max={p.max ?? 1}
                step={p.step ?? 0.1}
                digits={(p.step ?? 1) < 0.1 ? 2 : (p.step ?? 1) < 1 ? 1 : 0}
                onChange={change}
              />
            );
          })}
        </Group>
      )}
      <Group title={t.lab.weights} hint={t.lab.weightsHint} open>
        {catalogue.features.map((f) => (
          <Slider
            key={f.name}
            label={t.features[f.name] ?? f.name}
            value={state.weights[f.name] ?? 0}
            min={0}
            max={60}
            step={1}
            onChange={(v) => set({ ...state, weights: { ...state.weights, [f.name]: v } })}
          />
        ))}
      </Group>
      <Group title={t.lab.windows}>
        {catalogue.windows.map((w) => (
          <Slider
            key={w.name}
            label={t.windows[w.name] ?? w.name}
            value={state.windows[w.name] ?? w.default}
            min={w.min}
            max={w.max}
            step={5}
            onChange={(v) => set({ ...state, windows: { ...state.windows, [w.name]: v } })}
          />
        ))}
      </Group>
      <Group title={t.lab.preprocessing}>
        <Select
          label={t.lab.normaliser}
          value={state.normaliser}
          onChange={(normaliser) => set({ ...state, normaliser })}
          options={(["anchors", "zscore", "percentile"] as const).map((v) => ({
            value: v,
            label: t.lab.normalisers[v] ?? v,
          }))}
        />
        <Select
          label={t.lab.smoothing}
          value={state.smoothing}
          onChange={(smoothing) => set({ ...state, smoothing })}
          options={(["none", "ema", "median"] as const).map((v) => ({ value: v, label: t.lab.smoothings[v] ?? v }))}
        />
        {state.smoothing !== "none" && (
          <Slider
            label={t.lab.smoothingSeconds}
            value={state.seconds}
            min={1}
            max={60}
            step={1}
            onChange={(seconds) => set({ ...state, seconds })}
          />
        )}
      </Group>
      <Group title={t.lab.levels}>
        <Slider
          label={t.lab.yellowFrom}
          value={state.yellow}
          min={1}
          max={98}
          step={1}
          onChange={(yellow) => set(withLevels(state, { yellow }))}
        />
        <Slider
          label={t.lab.redFrom}
          value={state.red}
          min={2}
          max={99}
          step={1}
          onChange={(red) => set(withLevels(state, { red }))}
        />
        <Slider
          label={t.lab.hysteresis}
          value={state.hysteresis}
          min={0}
          max={20}
          step={1}
          onChange={(hysteresis) => set({ ...state, hysteresis })}
        />
      </Group>
    </>
  );
}

function Results({ data, state }: { data: Schemas["FuseResponse"]; state: LabState }) {
  const t = useT();
  const f = useFormat();
  const pairs = (index: (number | null)[]) => data.t.map((x, i) => [x, index[i] ?? null]);
  const compare = useCallback(
    (c: Tokens): Option => ({
      ...base(c),
      grid: { left: 48, right: 12, top: 30, bottom: 44 },
      tooltip: { ...base(c).tooltip, trigger: "axis", valueFormatter: (v: number | null) => f.num(v, 1) },
      xAxis: axis(c, t.common.time, {
        type: "value",
        max: data.t[data.t.length - 1],
        splitLine: { show: false },
        axisLabel: { color: c.soft, formatter: localNumber, showMaxLabel: false },
      }),
      yAxis: axis(c, t.common.indexAxis, { min: 0, max: 100, nameGap: 32 }),
      series: [
        {
          type: "line",
          name: t.lab.baseline,
          showSymbol: false,
          data: pairs(data.baseline.index),
          lineStyle: { width: 1.6, color: c.soft, type: "dashed" },
          itemStyle: { color: c.soft },
        },
        {
          type: "line",
          name: `${t.lab.mine}: ${t.fusers[state.type] ?? state.type}`,
          showSymbol: false,
          data: pairs(data.result.index),
          lineStyle: { width: 2.2, color: c.fusers[state.type] },
          itemStyle: { color: c.fusers[state.type] },
          markLine: limits(c, [
            { value: state.yellow, label: `${t.chart.yellowFrom} ${state.yellow}` },
            { value: state.red, label: `${t.chart.redFrom} ${state.red}` },
          ]),
        },
      ],
    }),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- `pairs` only reads `data`
    [data, state.type, state.yellow, state.red, t, f],
  );
  const contributions = useCallback(
    (c: Tokens): Option => ({
      ...base(c),
      grid: { left: 48, right: 12, top: 30, bottom: 44 },
      tooltip: { ...base(c).tooltip, trigger: "axis", valueFormatter: (v: number | null) => f.num(v, 1) },
      xAxis: axis(c, t.common.time, {
        type: "value",
        max: data.t[data.t.length - 1],
        splitLine: { show: false },
        axisLabel: { color: c.soft, formatter: localNumber, showMaxLabel: false },
      }),
      yAxis: axis(c, t.common.indexAxis, { min: 0, max: 100, nameGap: 32 }),
      series: FEATURES.map((name, i) => ({
        type: "line",
        stack: "index",
        name: t.features[name],
        showSymbol: false,
        data: pairs(data.result.contributions[name] ?? []),
        lineStyle: { width: 0 },
        areaStyle: { color: c.features[i], opacity: 0.85 },
        itemStyle: { color: c.features[i] },
      })),
    }),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- `pairs` only reads `data`
    [data, t, f],
  );
  const a = data.summary;
  const b = data.baseline_summary;
  const versus = (text: string) => `${t.lab.baseline}: ${text}`;
  return (
    <>
      <Card>
        <div className="grid grid-cols-2 gap-4 md:grid-cols-3 2xl:grid-cols-6">
          <Stat label={t.lab.median} value={f.num(a.median, 1)} second={versus(f.num(b.median, 1))} />
          <Stat label={t.lab.p90} value={f.num(a.p90, 1)} second={versus(f.num(b.p90, 1))} />
          <Stat
            label={t.lab.shareYellow}
            value={f.percent(a.share_yellow)}
            second={versus(f.percent(b.share_yellow))}
          />
          <Stat label={t.lab.shareRed} value={f.percent(a.share_red)} second={versus(f.percent(b.share_red))} />
          <Stat label={t.lab.scored} value={f.percent(a.scored_share)} second={versus(f.percent(b.scored_share))} />
          <Stat label={t.lab.difference} value={f.num(a.mean_abs_difference, 1)} second={t.lab.differenceHint} />
        </div>
      </Card>
      {a.median === null && <Notice tone="warn">{t.lab.noIndex}</Notice>}
      <ChartCard
        title={t.lab.compare}
        hint={
          <>
            {t.lab.computed(f.num(data.elapsed_ms))}
            {data.fitted_on > 0 && ` · ${t.lab.fitted(data.fitted_on)}`}
          </>
        }
        name={`${data.recording}-${state.type}`}
        option={compare}
        height={300}
        table={() => ({
          columns: [t.common.time, t.lab.mine, t.lab.baseline],
          rows: data.t.map((x, i) => [x, data.result.index[i] ?? null, data.baseline.index[i] ?? null]),
        })}
      />
      <ChartCard
        title={t.lab.contributions}
        hint={t.lab.contributionsHint}
        name={`${data.recording}-${state.type}-contributions`}
        option={contributions}
        height={260}
        table={() => ({
          columns: [t.common.time, ...FEATURES.map((n) => t.features[n] ?? n)],
          rows: data.t.map((x, i) => [x, ...FEATURES.map((n) => data.result.contributions[n]?.[i] ?? null)]),
        })}
      />
      {!data.monotone && <Notice>{t.lab.notMonotone}</Notice>}
    </>
  );
}

export default function Lab() {
  const t = useT();
  const local = useLocal();
  const [params, setParams] = useSearchParams();
  const dataset = params.get("dataset") ?? "baseline";
  const recording = params.get("recording") ?? "seq_E_combined";
  const type = params.get("fuser") ?? "linear";
  const catalogue = useQuery({ queryKey: ["fusers"], queryFn: () => api<FusersResponse>("/api/fusers") });
  const recordings = useQuery({
    queryKey: ["recordings", dataset],
    queryFn: () => api<Schemas["RecordingInfo"][]>(`/api/recordings?dataset=${q(dataset)}`),
  });
  const [edited, setEdited] = useState<LabState | null>(null);
  const state = edited ?? (catalogue.data ? defaults(catalogue.data, type) : null);
  const settled = useDebounced(state && JSON.stringify(state), 80);
  const fused = useQuery({
    queryKey: ["lab", dataset, recording, settled],
    queryFn: ({ signal }) =>
      post<Schemas["FuseResponse"]>(
        "/api/fuse",
        toRequest(JSON.parse(settled ?? "{}") as LabState, dataset, recording),
        signal,
      ),
    enabled: settled !== null && state !== null && usable(JSON.parse(settled) as LabState),
    placeholderData: keepPreviousData,
    gcTime: 30_000,
  });
  const go = (key: string, value: string) => {
    const next = new URLSearchParams(params);
    next.set(key, value);
    setParams(next, { replace: true });
  };
  if (catalogue.error) return <Failure error={catalogue.error} onRetry={() => void catalogue.refetch()} />;
  if (!catalogue.data || !state) return <Loading />;
  const available = catalogue.data.fusers.filter((f) => f.available);
  return (
    <>
      <PageTitle>{t.lab.title}</PageTitle>
      <div className="grid items-start gap-4 lg:grid-cols-[19rem_minmax(0,1fr)]">
        <Card className="lg:sticky lg:top-4 lg:max-h-[calc(100vh-2rem)] lg:overflow-y-auto">
          <div className="mb-3 space-y-3">
            <Select
              label={t.lab.recording}
              value={recording}
              onChange={(v) => go("recording", v)}
              options={(recordings.data?.filter((r) => r.cached) ?? [{ id: recording }]).map((r) => ({
                value: r.id,
                label: r.id,
              }))}
            />
            <Select
              label={t.lab.method}
              value={state.type}
              onChange={(v) => {
                // Weights, windows and limits stay: that makes approaches comparable.
                setEdited({ ...state, type: v, params: defaults(catalogue.data, v).params });
                go("fuser", v);
              }}
              options={available.map((f) => ({ value: f.type, label: local(f, "label") }))}
            />
            <Button onClick={() => setEdited(defaults(catalogue.data, state.type))} className="w-full">
              <RotateCcw aria-hidden className="size-4" />
              {t.lab.reset}
            </Button>
          </div>
          <Controls catalogue={catalogue.data} state={state} set={setEdited} />
          {available.length < catalogue.data.fusers.length && (
            <p className="text-soft border-line border-t pt-3 text-xs">{t.lab.supervised}</p>
          )}
        </Card>
        <div className="min-w-0 space-y-4" aria-busy={fused.isFetching}>
          {!usable(state) && <Notice tone="warn">{t.lab.noWeights}</Notice>}
          {fused.error && <Failure error={fused.error} onRetry={() => void fused.refetch()} />}
          {fused.isPending && usable(state) && <Loading />}
          {fused.data && !fused.error && usable(state) && <Results data={fused.data} state={state} />}
        </div>
      </div>
    </>
  );
}

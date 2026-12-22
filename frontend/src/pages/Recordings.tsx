import { useQuery } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router-dom";
import { api, q, type Schemas } from "../api/client";
import { Card, Failure, Loading, PageTitle, Select } from "../components/ui";
import { useFormat, useT } from "../i18n";

const unique = (values: string[]): string[] => [...new Set(values)].sort();

export default function Recordings() {
  const t = useT();
  const f = useFormat();
  const [params, setParams] = useSearchParams();
  const dataset = params.get("dataset") ?? "baseline";
  const subject = params.get("subject") ?? "";
  const scenario = params.get("scenario") ?? "";
  const datasets = useQuery({
    queryKey: ["datasets"],
    queryFn: () => api<Schemas["DatasetInfo"][]>("/api/datasets"),
    staleTime: 0,
  });
  const list = useQuery({
    queryKey: ["recordings", dataset],
    queryFn: () => api<Schemas["RecordingInfo"][]>(`/api/recordings?dataset=${q(dataset)}`),
    staleTime: dataset === "own" ? 0 : undefined,
  });
  const set = (key: string, value: string) => {
    const next = new URLSearchParams(key === "dataset" ? {} : params);
    if (value) next.set(key, value);
    else next.delete(key);
    setParams(next, { replace: true });
  };
  const all = list.data ?? [];
  const rows = all.filter((r) => (!subject || r.subject === subject) && (!scenario || r.scenario === scenario));
  const every = { value: "", label: t.common.all };

  return (
    <>
      <PageTitle>{t.recordings.title}</PageTitle>
      <Card>
        <div className="mb-4 flex flex-wrap gap-3">
          <Select
            label={t.recordings.dataset}
            className="w-52"
            value={dataset}
            onChange={(v) => set("dataset", v)}
            options={(datasets.data ?? [{ name: dataset, recordings: 0 }]).map((d) => ({
              value: d.name,
              label: `${t.recordings.datasets[d.name] ?? d.name} (${d.recordings})`,
            }))}
          />
          <Select
            label={t.recordings.subject}
            className="w-32"
            value={subject}
            onChange={(v) => set("subject", v)}
            options={[every, ...unique(all.map((r) => r.subject)).map((v) => ({ value: v, label: v }))]}
          />
          <Select
            label={t.recordings.scenario}
            className="w-64"
            value={scenario}
            onChange={(v) => set("scenario", v)}
            options={[
              every,
              ...unique(all.map((r) => r.scenario)).map((v) => ({ value: v, label: t.scenarios[v] ?? v })),
            ]}
          />
        </div>
        {list.isPending && <Loading />}
        {list.error && <Failure error={list.error} onRetry={() => void list.refetch()} />}
        {list.data && rows.length === 0 && (
          <p className="text-soft py-6 text-sm">
            {all.length > 0
              ? t.recordings.empty
              : dataset === "own"
                ? t.recordings.emptyOwn
                : t.recordings.emptyDataset}
          </p>
        )}
        {rows.length > 0 && (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-soft border-line border-b text-left">
                  {[
                    t.recordings.name,
                    t.recordings.subject,
                    t.recordings.scenario,
                    t.recordings.label,
                    t.recordings.annotated,
                  ].map((h) => (
                    <th key={h} scope="col" className="px-2 py-2 font-medium">
                      {h}
                    </th>
                  ))}
                  <th scope="col" className="px-2 py-2 text-right font-medium">
                    {t.recordings.duration}
                  </th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.id} className="border-line/60 hover:bg-raised/50 border-b last:border-0">
                    <td className="px-2 py-2">
                      {r.cached ? (
                        <Link
                          className="text-accent font-mono underline-offset-4 hover:underline"
                          to={`/recordings/${q(r.dataset)}/${q(r.id)}`}
                        >
                          {r.id}
                        </Link>
                      ) : (
                        <span className="font-mono">
                          {r.id} <span className="text-soft font-sans">({t.recordings.notCached})</span>
                        </span>
                      )}
                    </td>
                    <td className="px-2 py-2">{r.subject}</td>
                    <td className="px-2 py-2">{t.scenarios[r.scenario] ?? r.scenario}</td>
                    <td className="text-soft px-2 py-2">{t.labelKinds[r.label_kind] ?? r.label_kind}</td>
                    <td className="text-soft px-2 py-2">{r.has_truth ? t.common.yes : t.common.no}</td>
                    <td className="px-2 py-2 text-right">
                      {f.duration(r.duration_s)} {r.duration_s !== null && t.common.minutes}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </>
  );
}

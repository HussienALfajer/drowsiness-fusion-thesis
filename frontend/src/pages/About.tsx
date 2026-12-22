import { Card, Notice, PageTitle } from "../components/ui";
import { useT } from "../i18n";

export default function About() {
  const t = useT();
  return (
    <div className="max-w-5xl">
      <PageTitle>{t.about.title}</PageTitle>
      <div className="space-y-4">
        <Notice tone="warn">
          <p className="font-medium">{t.about.not}</p>
          <p>{t.about.notText}</p>
        </Notice>
        <Card title={t.about.method}>
          <ol className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
            {t.about.steps.map(([title, text], i) => (
              <li key={title} className="border-line border-t pt-2 text-sm">
                <p className="mb-1 font-medium">
                  {i + 1}. {title}
                </p>
                <p className="text-soft">{text}</p>
              </li>
            ))}
          </ol>
        </Card>
        <div className="grid gap-4 md:grid-cols-2">
          {(
            [
              [t.about.data, t.about.dataText],
              [t.about.limits, t.about.limitsText],
            ] as const
          ).map(([title, lines]) => (
            <Card key={title} title={title}>
              <ul className="space-y-2 text-sm">
                {lines.map((line) => (
                  <li key={line}>{line}</li>
                ))}
              </ul>
            </Card>
          ))}
        </div>
        <Card title={t.about.privacy}>
          <p className="text-sm">{t.about.privacyText}</p>
        </Card>
      </div>
    </div>
  );
}

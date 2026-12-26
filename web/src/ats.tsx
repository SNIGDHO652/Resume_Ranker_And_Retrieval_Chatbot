import { useState } from "react";
import { CheckCircle2, CircleAlert, ArrowRight, ScanText } from "lucide-react";
import { audit } from "../shared/report.mjs";
import type { Result } from "./workspace";

export default function Ats({
  ranked,
  semantic,
  jd,
  initial,
  ask,
  device,
}: {
  ranked: Result[];
  semantic: boolean;
  jd: string;
  initial: string;
  ask: (id: string) => void;
  device: string;
}) {
  const [id, select] = useState(initial);
  const result = ranked.find((d) => d.id === id) ?? ranked[0];
  const { groups, exp, metrics, score, checks, contact, quantified } = audit(
    result,
    semantic,
  );
  const title = result.rows.find((r) =>
    ["Title", "Designation"].includes(r.section),
  )?.quote;
  return (
    <div className="ats">
      <section className="atsSummary">
        <div>
          <label htmlFor="ats-id">
            <small>Resume to test</small>
          </label>
          <select
            id="ats-id"
            value={result.id}
            onChange={(e) => select(e.target.value)}
          >
            {ranked.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name}
              </option>
            ))}
          </select>
          <h2>{result.person || result.name}</h2>
          {title && <p>{title}</p>}
          <p>
            Documented experience · {exp.label}
            {exp.through}
          </p>
          <button className="link" onClick={() => ask(result.id)}>
            Ask about this candidate <ArrowRight size={16} />
          </button>
        </div>
        <div className="atsScore">
          <small>ATS estimate</small>
          <strong>
            {score}
            <span> / 100</span>
          </strong>
          <span>{semantic ? "MiniLM · " + device : "Keyword mode"}</span>
        </div>
      </section>
      <section>
        <h2>Job alignment</h2>
        <details>
          <summary>Review job requirements</summary>
          <p className="atsJD">{jd}</p>
        </details>
        {metrics.map(([label, fraction, weight]) => (
          <div className="metricLine" key={label}>
            <span>{label}</span>
            <meter min={0} max={1} value={fraction} aria-label={label} />
            <b>
              {Math.round(fraction * weight * 10) / 10} / {weight}
            </b>
          </div>
        ))}
        <h3>Matched terms · {result.matches.length}</h3>
        <p>{result.matches.join(", ") || "No exact matches."}</p>
        <h3>Missing terms · {result.missing.length}</h3>
        <p>{result.missing.join(", ") || "All requested terms are present."}</p>
        {result.missing.length > 0 && (
          <p className="fine">
            Add a missing term only if a real project, role or credential
            supports it.
          </p>
        )}
        <p className="fine">
          This estimate combines term coverage, semantic similarity when
          available, evidence in relevant sections and the checks below.
          Commercial ATS results vary. Use it to improve the document and review
          the sources before making decisions.
        </p>
      </section>
      <section>
        <h2>Parsing checks</h2>
        <p>Each check carries equal weight within document structure.</p>
        {checks.map(([label, passed, tip]) => (
          <div className="checkLine" key={label}>
            {passed ? (
              <CheckCircle2 size={19} color="#117253" aria-label="Passed" />
            ) : (
              <CircleAlert size={19} color="#a05c00" aria-label="Review" />
            )}
            <div>
              <b>{label}</b>
              {!passed && <p>{tip}</p>}
            </div>
          </div>
        ))}
        <h3>Editing tips · unscored</h3>
        {!contact && (
          <p>Check that your email or phone is readable as plain text.</p>
        )}
        {!quantified && (
          <p>
            Where possible, show the impact of a project with a verifiable
            result such as time saved or users served.
          </p>
        )}
        {contact && quantified && (
          <p>
            Contact details and a quantified result were detected. Check their
            accuracy in the source text.
          </p>
        )}
      </section>
      <section>
        <h2>
          <ScanText size={19} /> Parsed sections · {groups.length}
        </h2>
        <p>
          Open a section to review its text, page numbers and matched job terms.
        </p>
        {groups.map(({ section, evidence, matches }: any) => (
          <details key={section} className="sourceGroup">
            <summary>
              {section} · {evidence.length}{" "}
              {evidence.length === 1 ? "passage" : "passages"}
            </summary>
            {matches.length > 0 && <p>Matches · {matches.join(", ")}</p>}
            {evidence.map((r: any, i: number) => (
              <blockquote key={i}>
                {r.quote}
                <footer>Page {r.page}</footer>
              </blockquote>
            ))}
          </details>
        ))}
      </section>
    </div>
  );
}

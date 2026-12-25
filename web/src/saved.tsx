import { useEffect, useState } from "react";
import { api } from "./account";
import { Trash2, Download } from "lucide-react";
type Entry = { id: string; name: string; expires: number; size: number };
export default function Saved({
  owner,
  change,
  report,
  refresh,
}: {
  owner: string;
  change: (ids: string[]) => void;
  report: (err: unknown) => void;
  refresh: number;
}) {
  const [rows, setRows] = useState<Entry[]>([]),
    [ids, setIds] = useState<string[]>([]),
    [loading, busy] = useState(true),
    [days, setDays] = useState(0);
  useEffect(() => {
    let current = true;
    api("resumes", undefined, owner)
      .then((data) => {
        if (current) {
          setRows(data.items);
          setDays(data.days);
        }
      })
      .catch((e) => {
        if (current) report(e);
      })
      .finally(() => {
        if (current) busy(false);
      });
    return () => {
      current = false;
    };
  }, [owner, refresh]);
  function select(next: string[]) {
    setIds(next);
    change(next);
  }
  async function remove(r: Entry) {
    if (
      !confirm(
        "Permanently delete this saved resume? Any copy already open stays in memory until you clear the review.",
      )
    )
      return;
    busy(true);
    try {
      await api("resumes/" + r.id + "/delete", {}, owner);
      setRows((prev) => prev.filter((x) => x.id !== r.id));
      select(ids.filter((id) => id !== r.id));
    } catch (e) {
      report(e);
    } finally {
      busy(false);
    }
  }
  return (
    <div className="saved">
      <b>Saved resumes · {rows.length}</b>
      <p className="fine">
        {loading
          ? "Checking storage…"
          : days
            ? "Files and extracted text are encrypted and saved for " +
              days +
              " days. Select files to reuse or delete them here."
            : "Storage status unavailable."}
      </p>
      {rows.map((r) => (
        <div className="record" key={r.id}>
          <label>
            <input
              type="checkbox"
              disabled={loading}
              checked={ids.includes(r.id)}
              onChange={(e) =>
                select(
                  e.target.checked
                    ? [...ids, r.id]
                    : ids.filter((id) => id !== r.id),
                )
              }
            />
            <span>
              {r.name}
              <small>
                Expires {new Date(r.expires * 1000).toLocaleDateString()}
              </small>
            </span>
          </label>
          <a
            download
            aria-label={"Download " + r.name}
            href={"/api/resumes/" + r.id + "/original"}
          >
            <Download size={16} />
          </a>
          <button
            type="button"
            aria-label={"Delete " + r.name}
            disabled={loading}
            onClick={() => remove(r)}
          >
            <Trash2 size={16} />
          </button>
        </div>
      ))}
    </div>
  );
}

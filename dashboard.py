import json
from pathlib import Path

import pandas as pd
import streamlit as st

from benchmark import compare
from jobs import archived_jobs, read_result, status_of


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def show_results(folder, job):
    task = job["task"]
    try:
        result = read_result(folder, "results.json")
        data = json.loads(result)
    except Exception:
        st.error("Could not load the results. Check storage and try again.")
        return
    if task == "Statistics":
        details = data["columns"]
        values = {"Rows": data["rows"], "Columns": data["column_count"],
                  "Null cells": sum(c["missing"] for c in details)}
    else:
        values = {k: v for k, v in data.items() if not isinstance(v, list)}
    if values:
        for col, (label, value) in zip(st.columns(len(values)), values.items()):
            col.metric(label, f"{value:,}" if isinstance(value, int) else f"{value:.5g}", border=True)
    if task == "Statistics":
        st.dataframe(details, hide_index=True, width="stretch", column_config={
            "column": "Column", "data_type": "Type",
            "missing": "Null values", "distinct": "Distinct values",
        })
        st.caption("Distinct values include null once. Missing counts include nulls only.")
    if "hours" in data:
        st.bar_chart(data["hours"], x="hour", y="count", color="#1e40af")
        st.dataframe(data["hours"], hide_index=True)
    if "clusters" in data:
        st.bar_chart(data["clusters"], x="prediction", y="count", color="#1e40af")
        st.dataframe(data["clusters"], hide_index=True, column_config={"prediction": "Cluster"})
        if min(row["count"] for row in data["clusters"]) < 5:
            st.warning("A cluster has fewer than five rows. Check for outliers.")
    if "preview" in data:
        if data["preview"]:
            st.caption("Output preview · up to 20 rows")
            st.dataframe(data["preview"], hide_index=True, width="stretch")
        else:
            st.info("No rows remain after cleaning.")
    with st.container(horizontal=True):
        st.download_button("Download results", result, f"{task}.json",
                           "application/json", on_click="ignore")
        if job.get("has_rows") or (folder / "rows.csv.gz").is_file():
            try:
                rows = read_result(folder, "rows.csv.gz")
            except Exception:
                st.error("Could not load the CSV export. Check storage and try again.")
            else:
                st.download_button("Download all output rows", rows,
                                   f"{task}.csv.gz", "application/gzip", on_click="ignore")


def show_job(folder, archived=None):
    active = archived is None and status_of(folder)["status"] in ("Queued", "Running")

    @st.fragment(run_every=3 if active else None)
    def details():
        job = archived if archived is not None else status_of(folder)
        state = job["status"]
        if active and state in ("Failed", "Completed"):
            st.rerun()
        st.subheader(f"{job['task']} · {state}", anchor=False)
        st.text(job["dataset"])
        st.caption(f"Job {job['id'][:8]} · Submitted {job['submitted']} · "
                   f"Started {job.get('started', '—')} · Finished {job.get('finished', '—')}")
        with st.expander("Operation settings"):
            st.json(job["options"])
        if state == "Failed":
            st.error(job["error"])
        elif state == "Completed":
            st.caption(f"Execution time: {job['seconds']:,} s")
            show_results(folder, job)
        else:
            st.info("Updates every 3 seconds. You can switch to another page.")
    details()


def history(root):
    st.title("Job history", anchor=False)
    st.button("Refresh", icon=":material/refresh:")
    local = {p.parent.name: status_of(p.parent) for p in root.glob("*/status.json")}
    try:
        archived = {job["id"]: job for job in archived_jobs(root)}
    except Exception:
        st.warning("Could not load archived job history. Local jobs are still available.")
        archived = {}
    jobs = sorted({**archived, **local}.items(), key=lambda item: item[1]["submitted"], reverse=True)
    if not jobs:
        st.info("Your submitted jobs will appear here.")
        return
    table = [{"ID": job_id[:8], "Dataset": j["dataset"], "Operation": j["task"],
              "Status": j["status"], "Submitted (UTC)": j["submitted"],
              "Seconds": j.get("seconds")} for job_id, j in jobs]
    st.dataframe(table, hide_index=True, width="stretch")
    labels = {job_id: f"{job_id[:8]} · {j['task']} · {j['dataset']}" for job_id, j in jobs}
    selected = st.selectbox("Review job", labels.keys(), format_func=labels.get)
    show_job(root / selected, None if selected in local else archived[selected])


def performance():
    st.title("Performance", anchor=False)
    mode = st.radio("Benchmark", ["Local threads", "Cluster workers"], horizontal=True)
    mode_key = "threads" if mode == "Local threads" else "workers"
    folder = Path("outputs/benchmarks") / mode_key
    files = list(folder.glob("*/*.json"))
    if files:
        folder = max(files, key=lambda path: path.stat().st_mtime_ns).parent
    runs = [read(p) for p in folder.glob("*.json")]
    if not runs:
        st.info("No benchmark results recorded for this mode.")
        return

    try:
        if any(run.get("mode", mode_key) != mode_key for run in runs):
            raise ValueError(f"This folder contains results outside the {mode} mode.")
        rows = list(compare(runs))
    except ValueError as exc:
        st.warning(str(exc))
    else:
        run = runs[0]
        st.caption(f"Experiment {run['experiment_id']} · {run['data']} · Median of timed runs after warm-up")
        frame = pd.DataFrame(rows)
        st.bar_chart(frame.pivot(index="Size", columns="Task", values="Median (s)"),
                     stack=False, x_label=mode, y_label="Median time (s)")
        st.dataframe(frame.round(3), hide_index=True, width="stretch")
        st.caption("Speedup = baseline time / measured time. Efficiency = speedup / size × 100%.")
        st.download_button("Download table", frame.to_csv(index=False), "benchmark.csv", "text/csv")
    with st.expander("Raw timings in seconds"):
        st.json(runs)

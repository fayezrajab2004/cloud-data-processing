import json
from pathlib import Path

import pandas as pd
import streamlit as st

from benchmark import compare
from jobs import status_of


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def show_results(folder, task):
    path = folder / "results.json"
    data = read(path)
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
    rows = folder / "rows.csv.gz"
    with st.container(horizontal=True):
        st.download_button("Download results", path.read_bytes(), f"{task}.json",
                           "application/json", on_click="ignore")
        if rows.exists():
            st.download_button("Download all output rows", rows.read_bytes(),
                               f"{task}.csv.gz", "application/gzip", on_click="ignore")


def show_job(folder):
    active = status_of(folder)["status"] in ("Queued", "Running")

    @st.fragment(run_every=3 if active else None)
    def details():
        job = status_of(folder)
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
            show_results(folder, job["task"])
        else:
            st.info("Updates every 3 seconds. You can switch to another page.")
    details()


def history(root):
    st.title("Job history", anchor=False)
    st.button("Refresh", icon=":material/refresh:")
    jobs = sorted([status_of(p.parent) for p in root.glob("*/status.json")],
                  key=lambda j: j["submitted"], reverse=True)
    if not jobs:
        st.info("Your submitted jobs will appear here.")
        return
    table = [{"ID": j["id"][:8], "Dataset": j["dataset"], "Operation": j["task"],
              "Status": j["status"], "Submitted (UTC)": j["submitted"],
              "Seconds": j.get("seconds")} for j in jobs]
    st.dataframe(table, hide_index=True, width="stretch")
    labels = {j["id"]: f"{j['id'][:8]} · {j['task']} · {j['dataset']}" for j in jobs}
    selected = st.selectbox("Review job", labels.keys(), format_func=labels.get)
    show_job(root / selected)


def performance():
    st.title("Performance", anchor=False)
    mode = st.radio("Benchmark", ["Local threads", "Cluster workers"], horizontal=True)
    folder = Path("outputs/benchmarks") / mode.split()[1]
    runs = [read(p) for p in folder.glob("*.json")]
    if not any(r["size"] == 1 for r in runs):
        st.info("No baseline recorded. Run benchmark.py with a size of 1 first.")
        return
    if len({r["data"] for r in runs}) != 1:
        st.warning("These measurements use different datasets. Repeat with one input.")
        return
    st.caption(f"{runs[0]['data']} · Median of timed runs after warm-up · Raw records")
    frame = pd.DataFrame(compare(runs))
    st.bar_chart(frame.pivot(index="Size", columns="Task", values="Median (s)"),
                 stack=False, x_label=mode, y_label="Median time (s)")
    st.dataframe(frame.round(3), hide_index=True, width="stretch")
    st.caption("Speedup = baseline time / measured time. Efficiency = speedup / size × 100%.")
    st.download_button("Download table", frame.to_csv(index=False), "benchmark.csv", "text/csv")
    with st.expander("Raw timings in seconds"):
        st.json(runs)

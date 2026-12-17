import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import streamlit as st
from pyspark.sql.types import NumericType, TimestampNTZType, TimestampType

from dashboard import history, performance, show_job
from jobs import read_source, remember_input, restore_input, store_source, submit
from spark_manager import get_spark


SAMPLE = Path("data/yellow_tripdata_2024-01.parquet")
TASKS = ["Statistics", "Preparation", "Correlation", "Hourly trips", "Linear regression", "K-Means"]
st.set_page_config(page_title="Spark Explorer", layout="wide")


@st.cache_resource(show_spinner=False)
def resources():
    spark = get_spark(os.getenv("SPARK_MASTER", "local[2]"))
    return spark, ThreadPoolExecutor(max_workers=1)


def choose_source(root):
    file = st.file_uploader("Upload CSV, JSON or Parquet", type=["csv", "json", "parquet"])
    if file is None and SAMPLE.is_file() and st.button("Use NYC taxi sample"):
        file = SAMPLE
    if file is None:
        return
    multiline = False
    if file.name.lower().endswith(".json"):
        start = bytes(file.getbuffer()[:1024]).removeprefix(b"\xef\xbb\xbf").lstrip()
        multiline = start.startswith(b"[")
    try:
        with st.spinner("Saving file…"):
            location = store_source(file, root / "inputs")
    except Exception:
        st.error("Upload failed. Check the connection and storage permissions, then select the file again.")
        return
    st.session_state.restore = False
    st.session_state.source = dict(name=file.name, location=location, multiline=multiline)
    st.session_state.save_reference = True
    st.rerun()


def preferred(columns, defaults):
    return [name for name in defaults if name in columns] or columns[:2]


def controls(schema, task):
    if task == "Statistics":
        return {}

    options = {}
    names = schema.names
    if st.checkbox("Remove rows with missing values", key="clean_missing"):
        options["missing"] = st.multiselect("Check these columns", names, default=names)
        if not options["missing"]:
            st.info("Select at least one column to check.")
            return
    options["duplicates"] = st.checkbox("Remove duplicate rows", key="clean_duplicates")
    if task == "Preparation":
        if not (options.get("missing") or options["duplicates"]):
            st.info("Choose a cleaning operation to preview and download the prepared data.")
            return
        return options
    if task == "Hourly trips":
        dates = [c.name for c in schema if isinstance(c.dataType, (TimestampType, TimestampNTZType))]
        if not dates:
            st.info("This operation needs timestamps with a time of day, not just a date.")
            return
        options["columns"] = [st.selectbox("Timestamp", dates)]
        return options

    numeric = [c.name for c in schema if isinstance(c.dataType, NumericType)]
    if len(numeric) < 2:
        st.info("Choose a dataset with at least two numeric columns.")
        return
    defaults = preferred(numeric, ["trip_distance", "fare_amount"])
    if task == "Correlation":
        selected = st.multiselect("Two numeric columns", numeric, defaults, max_selections=2)
        if len(selected) != 2:
            return
    elif task == "Linear regression":
        index = numeric.index("fare_amount") if "fare_amount" in numeric else len(numeric) - 1
        target = st.selectbox("Target", numeric, index=index)
        available = [n for n in numeric if n != target]
        features = st.multiselect("Features", available,
                                  preferred(available, ["trip_distance", "passenger_count"]))
        if not features:
            return
        selected = features + [target]
        options["target"] = target
    else:
        selected = st.multiselect("Features", numeric, defaults)
        options["k"] = st.number_input("Clusters (k)", 2, 30, 3)
        options["scale"] = st.checkbox("Standardize features", value=True)
        if not selected:
            return
    options["columns"] = selected
    return options


def explore(root):
    state = st.session_state
    source = state.source
    title, action = st.columns([4, 1])
    title.text(source["name"])
    if action.button("Change file"):
        for key in ("source", "latest", "snapshot", "save_reference", "clean_duplicates", "clean_missing"):
            state.pop(key, None)
        st.rerun()

    if source["name"].lower().endswith(".json"):
        multiline = st.checkbox("Read as one JSON document", value=source["multiline"],
                                key="multiline", help="Leave unchecked for JSON Lines.")
        if multiline != source["multiline"]:
            source["multiline"] = multiline
            state.save_reference = True
            state.pop("snapshot", None)
            state.pop("latest", None)

    if state.get("save_reference"):
        try:
            remember_input(root, source)
            state.save_reference = False
        except Exception:
            st.warning("The file is open, but its link could not be saved for the next session.")

    if "snapshot" not in state:
        try:
            with st.spinner("Reading data…"), TemporaryDirectory() as staging:
                spark, _ = resources()
                data = read_source(spark, source["location"], source["multiline"], staging)
                names = {c.lower() for c in data.columns if c.strip()}
                if not names or len(names) != len(data.columns):
                    st.error("Check that the file has unique column names.")
                    return
                state.snapshot = data.schema, data.limit(20).toPandas()
        except Exception:
            st.error("Cannot open this file. Check the file format, storage access and Spark connection.")
            st.button("Retry")
            return

    schema, preview = state.snapshot
    if preview.empty:
        st.warning("No rows found. Choose another file.")
        return
    with st.expander(f"Preview · {len(preview)} rows shown · {len(schema)} columns", expanded=True):
        st.dataframe(preview, hide_index=True, height=min(260, 39 + 35 * len(preview)))

    task = st.selectbox("Operation", TASKS)
    options = controls(schema, task)
    if options is not None and st.button("Run job", type="primary"):
        options["multiline"] = source["multiline"]
        spark, pool = resources()
        try:
            state.latest = submit(pool, spark, root, source["name"], source["location"], task, options)
        except OSError:
            st.error("Could not save the job. Check disk space and write permissions.")
    if "latest" in state:
        show_job(state.latest)


def main():
    state = st.session_state
    workspace = st.query_params.get("workspace", "")
    returning = bool(re.fullmatch(r"[0-9a-f]{32}", workspace))
    if not returning:
        workspace = uuid4().hex
        st.query_params["workspace"] = workspace
    if state.get("workspace_id") != workspace:
        state.clear()
        state.workspace_id = workspace
        state.restore = returning
    root = Path("outputs/jobs") / workspace
    st.title("Spark Explorer", anchor=False)
    page = st.radio("Navigation", ["Workspace", "Job history", "Performance"],
                    horizontal=True, label_visibility="collapsed")
    if page == "Job history":
        history(root)
    elif page == "Performance":
        performance()
    else:
        if state.restore:
            try:
                saved = restore_input(root)
                if saved:
                    state.source = saved
                state.restore = False
            except Exception:
                st.warning("Could not restore the last file. Retry or choose another file.")
                st.button("Retry restore")
        if "source" in state:
            explore(root)
        else:
            choose_source(root)


main()

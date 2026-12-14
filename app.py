import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import streamlit as st
from pyspark.sql.types import NumericType, TimestampNTZType, TimestampType

from dashboard import history, performance, show_job
from jobs import read_source, store_source, submit
from spark_manager import get_spark


SAMPLE = Path("data/yellow_tripdata_2024-01.parquet")
AZURE = bool(os.getenv("AZURE_STORAGE_ACCOUNT"))
st.set_page_config(page_title="Spark Explorer", layout="wide")
st.html(Path(__file__).with_name("style.css"))


@st.cache_resource
def resources():
    spark = get_spark(os.getenv("SPARK_MASTER", "local[2]"))
    return spark, ThreadPoolExecutor(max_workers=1)



def choose_source():
    left, right = st.columns([3, 2], gap="medium")
    with left.container(border=True, key="upload"):
        st.subheader("Upload a dataset", anchor=False)
        upload = st.file_uploader(
            "Choose a CSV, JSON or Parquet file",
            type=["csv", "json", "parquet"],
        )
        if upload:
            return upload

    with right.container(border=True, key="example"):
        st.caption("SAMPLE DATASET")
        st.subheader("NYC Yellow Taxi", anchor=False)
        st.write("January 2024 · Parquet")
        if SAMPLE.is_file():
            if st.button("Open sample", icon=":material/arrow_forward:"):
                return SAMPLE
        else:
            st.link_button("Get the sample", "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet")


def preferred(columns, defaults):
    return [name for name in defaults if name in columns] or columns[:2]


def controls(schema, task):
    options = {}
    names = schema.names
    numeric = [c.name for c in schema if isinstance(c.dataType, NumericType)]
    dates = [c.name for c in schema if isinstance(c.dataType, (TimestampType, TimestampNTZType))]
    if task == "Statistics":
        st.caption("Count rows, columns, types, nulls and distinct values across the entire dataset.")
        return options

    if task != "Preparation":
        st.caption("Cleaning is applied before this operation. The original file stays unchanged.")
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
    elif task == "Hourly trips":
        if not dates:
            st.info("This operation needs timestamps with a time of day, not just a date.")
            return
        options["columns"] = [st.selectbox("Timestamp", dates)]
    else:
        if len(numeric) < 2:
            st.info("This operation needs at least two numeric columns.")
            return
        defaults = preferred(numeric, ["trip_distance", "fare_amount"])
        if task == "Correlation":
            selected = st.multiselect("Two numeric columns", numeric, defaults, max_selections=2)
            if len(selected) != 2:
                return
        elif task == "Linear regression":
            target = st.selectbox("Target", numeric, index=numeric.index("fare_amount")
                                  if "fare_amount" in numeric else len(numeric)-1)
            available = [n for n in numeric if n != target]
            features = st.multiselect("Features", available,
                                      preferred(available, ["trip_distance", "passenger_count"]))
            if not features:
                return
            selected = features + [target]
            options["target"] = target
            st.caption("80/20 split · seed 42 · output contains test predictions only.")
        else:
            selected = st.multiselect("Features", numeric, defaults)
            options["k"] = st.number_input("Clusters (k)", 2, 30, 3)
            options["scale"] = st.checkbox("Standardize features", value=True)
            if not selected:
                return
        options["columns"] = selected
        st.caption("Rows with null, infinite or NaN values in selected inputs are excluded.")
    return options


def explore(source, root):
    state = st.session_state
    title, action = st.columns([4, 1])
    title.text(source.name)
    if action.button("Change file", width="stretch"):
        for key in ("source", "location", "latest", "snapshot", "clean_duplicates", "clean_missing"):
            state.pop(key, None)
        st.rerun()

    multiline = False
    if source.name.lower().endswith(".json"):
        start = bytes(source.getbuffer()[:1024]).removeprefix(b"\xef\xbb\xbf").lstrip()
        multiline = st.checkbox("Read as one JSON document (multi-line)", value=start.startswith(b"["),
                                help="Leave unchecked for JSON Lines.")
    try:
        if "location" not in state:
            with st.spinner("Saving input…"):
                state.location = store_source(source, root / "inputs")
        if "snapshot" not in state or state.snapshot[0] != multiline:
            state.pop("latest", None)
            with st.spinner("Reading with Spark…"), TemporaryDirectory() as staging:
                spark, _ = resources()
                data = read_source(spark, state.location, multiline, staging)
                if not data.columns or len(set(c.lower() for c in data.columns)) != len(data.columns):
                    raise ValueError("Use unique, non-empty column names.")
                state.snapshot = (multiline, data.schema, data.limit(20).toPandas())
    except Exception as exc:
        st.error("Could not read the file. Check the format, JSON mode or storage configuration.")
        if not AZURE:
            st.code(str(exc)[:500])
        return

    _, schema, preview = state.snapshot
    if preview.empty:
        st.warning("No rows found. Choose a different file.")
        return
    with st.expander(f"Data preview · {len(preview)} rows shown · {len(schema)} columns", expanded=True):
        st.dataframe(preview, hide_index=True, width="stretch", height=min(260, 39 + 35 * len(preview)))

    with st.container(border=True, key="operations"):
        task = st.selectbox("Operation", ["Statistics", "Preparation", "Correlation", "Hourly trips",
                                          "Linear regression", "K-Means"])
        options = controls(schema, task)
        if options is not None:
            options["multiline"] = multiline
            label = "Calculate statistics" if task == "Statistics" else "Run job"
            if st.button(label, type="primary", icon=":material/play_arrow:"):
                spark, pool = resources()
                state.latest = submit(pool, spark, root, source.name, state.location, task, options)
    if "latest" in state:
        st.caption("LAST SUBMITTED JOB")
        show_job(state.latest)


def main():
    mode = "Azure Blob" if AZURE else "Local"
    st.html(f'<div class="brand">Spark Explorer <span>PySpark · {mode}</span></div>')
    previous = st.session_state.get("workspace_id", "")
    workspace = st.query_params.get("workspace", previous)
    if not re.fullmatch(r"[0-9a-f]{32}", workspace):
        workspace = uuid4().hex
    if st.query_params.get("workspace") != workspace:
        st.query_params["workspace"] = workspace
    if previous and previous != workspace:
        st.session_state.clear()
    st.session_state.workspace_id = workspace
    root = Path("outputs/jobs") / workspace
    page = st.radio("Navigation", ["Workspace", "Job history", "Performance"],
                    horizontal=True, label_visibility="collapsed")
    if page == "Job history":
        history(root)
    elif page == "Performance":
        performance()
    elif "source" in st.session_state:
        explore(st.session_state.source, root)
    else:
        st.title("Explore your data", anchor=False)
        st.write("Preview, clean and analyze datasets with Apache Spark.")
        selected = choose_source()
        if selected is not None:
            st.session_state.source = selected
            st.rerun()


main()

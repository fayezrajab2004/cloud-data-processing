from pyspark.sql import functions as F


def measures(data):
    """Return dataset totals and one displayable record per column."""
    # Internal names also support uploaded headers containing dots or spaces.
    names = [f"c{i}" for i in range(len(data.columns))]
    frame = data.toDF(*names)
    totals = frame.agg(
        F.count("*").alias("rows"),
        *[F.count(name).alias(name) for name in names],
    ).first()

    columns = []
    for name, (column, dtype) in zip(names, data.dtypes):
        columns.append({
            "column": column,
            "data_type": dtype,
            "missing": totals["rows"] - totals[name],
            # Keep the original behavior: null counts as one distinct value.
            "distinct": frame.select(name).distinct().count(),
        })

    return {"rows": totals["rows"], "column_count": len(columns), "columns": columns}

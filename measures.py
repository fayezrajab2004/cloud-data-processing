def measures(data):
    print("Rows:", data.count())
    print("Columns:", len(data.columns))
    print("Data Types:", data.dtypes)

    print("Missing Values:")

    for column in data.columns:
        missing = data.filter(data[column].isNull()).count()
        print(column, ":", missing)

    print("Distinct Values:")

    for column in data.columns:
        distinct = data.select(column).distinct().count()
        print(column, ":", distinct)
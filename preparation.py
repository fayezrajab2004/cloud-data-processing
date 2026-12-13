def remove_missing(data, columns=None):
    return data.dropna(subset=columns)


def remove_duplicates(data):
    return data.dropDuplicates()


def prepare(data, missing_columns, duplicates):
    if missing_columns:
        data = remove_missing(data, missing_columns)
    if duplicates:
        data = remove_duplicates(data)
    return data

from pathlib import Path


def resolve_dataset_path(filename: Path | str, dataset_file: Path | str) -> Path:
    if not isinstance(filename, Path):
        filename = Path(filename)

    if filename.is_absolute():
        return filename

    if not isinstance(dataset_file, Path):
        dataset_file = Path(dataset_file)

    return dataset_file.absolute().parent / filename

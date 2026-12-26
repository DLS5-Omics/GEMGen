def read_lines(path: str):
    lines = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip("\n")
            if s.strip() == "":
                continue
            lines.append(s)
    return lines


def ensure_distinct_output(output, *inputs):
    """Protect input data against accidental in-place replacement."""
    from pathlib import Path
    target = Path(output).resolve()
    if any(target == Path(value).resolve() for value in inputs if value is not None):
        raise ValueError("Output would overwrite input data.")


def atomic_write(path, write):
    """Publish a single complete file in the destination filesystem."""
    import tempfile
    from pathlib import Path
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        pending = Path(directory) / "output"
        write(pending)
        pending.replace(target)

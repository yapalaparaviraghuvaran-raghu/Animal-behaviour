from pathlib import Path


def clear_generated_files(output_dir, filenames):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for filename in filenames:
        if Path(filename).name != filename:
            raise ValueError(f"Output cleanup only accepts filenames: {filename}")

        output_path = output_dir / filename
        if output_path.exists():
            if not output_path.is_file():
                raise IsADirectoryError(f"Expected a generated output file: {output_path}")
            output_path.unlink()

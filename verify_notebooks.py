"""Run every notebook in its own kernel and retain outputs under .executed."""

import base64
import json
import math
import re
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient
import nbformat


def selected_outputs(notebook):
    images = []
    text = []
    for cell in notebook.cells:
        for item in cell.get("outputs", []):
            png = item.get("data", {}).get("image/png")
            if png:
                images.append(base64.b64decode(png, validate=True))
            if item.output_type == "stream" and item.name == "stdout":
                text.append(item.text)
    return images, "".join(text)


def verify_numbers(expected, actual):
    pattern = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?"
    reference = re.findall(pattern, expected)
    values = re.findall(pattern, actual)
    if (re.sub(pattern, "#", expected) != re.sub(pattern, "#", actual)
            or len(reference) != len(values)
            or not all(math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-10)
                       for a, b in zip(reference, values))):
        raise ValueError("Published numerical output differs from the clean run")


def main():
    root = Path(__file__).resolve().parent
    output = root / ".executed"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory() as directory:
        kernels = Path(directory)
        kernel = kernels / "pricing"
        kernel.mkdir()
        (kernel / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Options pricing verification",
            "language": "python",
        }), encoding="utf-8")
        specs = KernelSpecManager(kernel_dirs=[str(kernels)], ensure_native_kernel=False)
        for filename in sorted(root.glob("*.ipynb")):
            notebook = nbformat.read(filename, as_version=4)
            nbformat.validate(notebook)
            published, reference = selected_outputs(notebook)
            if not published or any(not png.startswith(b"\x89PNG\r\n\x1a\n") for png in published):
                raise ValueError(f"Missing published PNG: {filename.name}")
            for cell in notebook.cells:
                if cell.cell_type == "code":
                    cell.outputs = []
                    cell.execution_count = None
            manager = KernelManager(kernel_name="pricing", kernel_spec_manager=specs)
            NotebookClient(notebook, km=manager, timeout=90, startup_timeout=45,
                           resources={"metadata": {"path": str(root)}}).execute(cleanup_kc=True)
            images, computed = selected_outputs(notebook)
            if len(images) != len(published):
                raise ValueError(f"Chart count changed: {filename.name}")
            verify_numbers(reference, computed)
            for number, png in enumerate(images, 1):
                (output / f"{filename.stem}-{number}.png").write_bytes(png)
            nbformat.write(notebook, output / filename.name)
            print(f"{filename.name}: {len(images)} chart(s), numerical outputs verified", flush=True)


if __name__ == "__main__":
    main()

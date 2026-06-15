"""Execute all notebooks headlessly to verify they run end-to-end."""
import pathlib
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = pathlib.Path(__file__).resolve().parent.parent
ep = ExecutePreprocessor(timeout=900, kernel_name="python3")

for nb_path in sorted((ROOT / "notebooks").glob("*.ipynb")):
    nb = nbformat.read(nb_path, as_version=4)
    try:
        ep.preprocess(nb, {"metadata": {"path": str(ROOT)}})
        print(f"OK   {nb_path.name}")
    except Exception as ex:
        print(f"FAIL {nb_path.name}: {type(ex).__name__}: {ex}")

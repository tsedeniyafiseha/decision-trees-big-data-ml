"""Execute both notebooks from fresh kernels and save their verified outputs.

Run from the repository root: .venv/bin/python run_notebooks.py
Requires the environment in requirements.txt, including nbclient and ipykernel.
"""
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main():
    root = Path(__file__).resolve().parent
    for path in sorted(root.glob('0[12]_*.ipynb')):
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)

        def report(cell_index, **kwargs):
            print(f'{path.name}: executing cell {cell_index + 1}', flush=True)

        client = NotebookClient(
            notebook, timeout=1200, kernel_name='python3',
            resources={'metadata': {'path': str(root)}}, on_cell_execute=report,
        )
        try:
            client.execute()
        finally:
            # Retain partial output too, so a failing cell remains inspectable.
            nbformat.write(notebook, path)
        errors = [output for cell in notebook.cells if cell.cell_type == 'code'
                  for output in cell.outputs if output.output_type == 'error']
        assert not errors, f'{path.name} contains execution errors'
        nbformat.validate(notebook)
        print(f'PASS: {path.name}', flush=True)


if __name__ == '__main__':
    main()

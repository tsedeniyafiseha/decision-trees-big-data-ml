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

        # Clear ALL previous results before starting. If execution is interrupted,
        # unexecuted cells must not retain outputs from an older successful run.
        for cell in notebook.cells:
            if cell.cell_type == 'code':
                cell.execution_count = None
                cell.outputs = []
                cell.metadata.pop('execution', None)
        nbformat.write(notebook, path)

        def report(cell_index, **kwargs):
            print(f'{path.name}: executing cell {cell_index + 1}', flush=True)

        client = NotebookClient(
            notebook, timeout=1200, kernel_name='python3',
            resources={'metadata': {'path': str(root)}}, on_cell_execute=report,
            allow_errors=False,
        )
        try:
            client.execute()
        finally:
            # Retain partial output too, so a failing cell remains inspectable.
            nbformat.write(notebook, path)
        errors = [output for cell in notebook.cells if cell.cell_type == 'code'
                  for output in cell.outputs if output.output_type == 'error']
        if errors:
            raise RuntimeError(f'{path.name} contains execution errors')
        code_cells = [cell for cell in notebook.cells if cell.cell_type == 'code']
        counts = [cell.execution_count for cell in code_cells]
        if counts != list(range(1, len(code_cells) + 1)):
            raise RuntimeError(f'{path.name}: incomplete or out-of-order execution')
        output_text = '\n'.join(output.get('text', '') for cell in code_cells
                                for output in cell.outputs)
        if 'FitFailedWarning' in output_text or 'test scores are non-finite' in output_text:
            raise RuntimeError(f'{path.name}: cross-validation fits failed')
        nbformat.validate(notebook)
        print(f'PASS: {path.name} ({len(code_cells)} cells)', flush=True)


if __name__ == '__main__':
    main()

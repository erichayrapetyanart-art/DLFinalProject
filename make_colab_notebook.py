"""Build colab.ipynb: a notebook that contains all the code files of the project.

Run again after every change of the code:  python make_colab_notebook.py
"""

import json

CODE_FILES = ["config.py", "download_data.py", "data.py", "methods.py",
              "train.py", "run_all.py", "make_figures.py"]


def text_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code_cell(code):
    return {"cell_type": "code", "metadata": {}, "source": code,
            "outputs": [], "execution_count": None}


cells = [
    text_cell("# EuroSAT: transfer learning versus training from scratch\n"
              "First choose **Runtime > Change runtime type > T4 GPU**, then run the cells from top to bottom."),
    text_cell("## 1. Check the GPU"),
    code_cell("import torch\nprint(torch.__version__, torch.cuda.is_available())\n"
              "print(torch.cuda.get_device_name(0))"),
    text_cell("## 2. Write the code files"),
]
for name in CODE_FILES:
    with open(name) as file:
        cells.append(code_cell(f"%%writefile {name}\n" + file.read()))

cells += [
    text_cell("## 3. Download the data"),
    code_cell("!python download_data.py"),
    text_cell("## 4. Speed and correctness test (validation set only)\n"
              "The same two runs were done on the Mac, so the accuracies can be compared."),
    code_cell("!python train.py --method scratch --images-per-class 100 --seed 100 --head-lr 0.003 "
              "--backbone-lr 0.003 --no-test --output /content/check.csv\n"
              "!python train.py --method frozen --images-per-class 100 --seed 100 --head-lr 0.003 "
              "--no-test --output /content/check.csv"),
    text_cell("## 5. Choose the learning rates (validation set)"),
    code_cell("!python run_all.py tune\n!python run_all.py sweep"),
    text_cell("## 6. Final runs (test set)\n"
              "The learning rates in `config.py` were chosen with section 5."),
    code_cell("!python run_all.py\n!python run_all.py lengths"),
    text_cell("## 7. Show the CSV files\n"
              "Colab deletes its files when it disconnects, so copy these (or download the `results` folder)."),
    code_cell("!tail -n +1 results/*.csv"),
]

notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 4,
            "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"}}}
with open("colab.ipynb", "w") as file:
    json.dump(notebook, file, indent=1)
print("Wrote colab.ipynb")

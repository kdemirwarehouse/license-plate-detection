# Contributing

```bash
git clone https://github.com/kdemirwarehouse/license-plate-detection
cd license-plate-detection
pip install -e ".[api,dev]"
```

Set `GIT_LFS_SKIP_SMUDGE=1` when cloning to skip the PyTorch weights, which only training needs.

Before opening a pull request, run:

```bash
ruff check . && ruff format --check . && mypy
pytest -m "not models"   # fast, uses fake models
pytest -m models         # reads the sample photos with the real models
```

**Adding a country:** add its pattern to `src/platelens/formats.py`, and cases to
`tests/test_formats.py`. Link the official format in the pull request.

**Adding photos:** use only photos you may publish, without identifiable people. Add the expected
text to `assets/samples/labels.csv`.

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org).

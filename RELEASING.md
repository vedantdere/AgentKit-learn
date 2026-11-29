# Releasing aklearn

## First release: 0.1.0

This release is experimental alpha software. `v0.1.0` is the first version tag;
it is not a claim of stable 1.0 compatibility. The GitHub repository's visibility,
a Git tag, a GitHub Release and a PyPI upload are separate actions.

Before announcing, confirm the tagged code has passing CI, make the repository
public if desired, and enable GitHub private vulnerability reporting. A tag alone
does not change repository visibility or upload anything to PyPI.

## One-time account configuration

1. Create PyPI and TestPyPI accounts and configure the required account security.
2. For a new project, add a **pending trusted publisher** at
   <https://pypi.org/manage/account/publishing/> (and separately on TestPyPI).
3. Use these exact fields:

   | Field | Value |
   | --- | --- |
   | PyPI project | `aklearn` |
   | GitHub owner | `vedantdere` |
   | Repository | `AgentKit-learn` |
   | Workflow filename | `publish.yml` |
   | Environment | `pypi` (or `testpypi` on TestPyPI) |

4. Create matching GitHub environments `pypi` and `testpypi`. Add required reviewers
   if available and appropriate for your repository/account.

A pending publisher does not reserve the package name. Verify that `aklearn` is
available or owned by you before publishing; otherwise choose an available
**distribution** name in pyproject.toml. The Python import can remain `aklearn`.
No PyPI API token needs to be stored in this repository for Trusted Publishing.

## Build and validate

```bash
python -m pip install -e '.[dev,claude,examples]' twine
ruff check src tests examples
python -m pytest
python -m build
python -m twine check dist/*
```

Version values in `pyproject.toml` and `src/aklearn/__init__.py` must match.
Inspect wheel/sdist contents: never include environment files, API keys, parsed
datasets or saved experiment artifacts. The source distribution contains the
example scripts; the wheel contains the importable package.

## Publish a validated tag

After the release code is reviewed and CI passes:

```bash
git tag -a v0.1.0 -m 'aklearn 0.1.0: initial experimental release'
git push origin v0.1.0
```

If the tag already exists, do not overwrite it. Use the existing release or bump
both package version values and create a new tag.

After `publish.yml` is on the default branch, open GitHub Actions → **Publish package**
→ **Run workflow**. Supply `v0.1.0` and choose `testpypi` first. The workflow checks
out that tag, verifies its version, runs lint/tests, builds distributions and checks
metadata before uploading using GitHub OIDC. Configure publishers separately for
each index. Once satisfied, run again with target `pypi`.

Test an installation from TestPyPI in a separate environment. Its dependency index
may lack normal dependencies; install required dependencies from PyPI first, then:

```bash
python -m pip install --index-url https://test.pypi.org/simple/ --no-deps aklearn==0.1.0
```

After the production upload completes, verify in a fresh environment:

```bash
python -m pip install 'aklearn[claude]==0.1.0'
python -c 'import aklearn; print(aklearn.__version__)'
```

Do not announce `pip install aklearn` as available until the actual PyPI upload and
installation check succeed. PyPI versions cannot be overwritten with different
files. Publish a new version for corrections. The workflow is manual: pushing a tag
alone does not start a PyPI upload. GitHub release notes can use CHANGELOG.md.

Official references:
- <https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/>
- <https://docs.pypi.org/trusted-publishers/using-a-publisher/>

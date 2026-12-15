# Publishing MoMo to PyPI

The distribution is `momo-torch`. Python imports it as `momo`. The first release is `0.1.0`, tagged `v0.1.0`.

**Publishing a stable GitHub Release starts the PyPI workflow.** Pushing to main runs CI. Pushing a tag alone or saving a draft does not publish to PyPI. The workflow skips PyPI upload for GitHub prereleases.

## One-time setup

1. [Register on PyPI](https://pypi.org/account/register/) or sign in with the account that should own the initial project. Verify your email, enable two-factor authentication in [account settings](https://pypi.org/manage/account/) and store recovery codes securely. No PyPI API token or GitHub secret is needed.
2. With repository administrator access, check [Actions settings](https://github.com/openvoxelmed/momo-torch/settings/actions). Enable GitHub Actions and allow the actions used by the workflows, including `pypa/gh-action-pypi-publish`.
3. Open [GitHub environments](https://github.com/openvoxelmed/momo-torch/settings/environments), select **New environment**, enter `pypi` and configure it. Where available, restrict deployments to selected **tags** matching `v*`. Consider a required reviewer. If you are the sole maintainer, ensure someone can approve your own deployment before preventing self-review.
4. Open [PyPI publishing settings](https://pypi.org/manage/account/publishing/). Under **Add a new pending publisher**, choose GitHub and enter these exact values.

| PyPI field | Value |
| --- | --- |
| PyPI project name | `momo-torch` |
| Owner | `openvoxelmed` |
| Repository name | `momo-torch` |
| Workflow name | `publish.yml` |
| Environment name | `pypi` |

Click **Add**. Use only the workflow filename, without the directory. A pending publisher does not reserve the project name. If the project already exists under your control, configure the publisher in that project's settings instead. The first successful upload creates the project and converts the pending publisher into a regular one.

## Release 0.1.1 when ready

1. Check that the release preparation is committed locally. Replace `Unreleased` in the 0.1.1 changelog heading with the actual release date. Confirm the version in `pyproject.toml` is `0.1.1`. Keep unrelated local files out of the commit.
2. Push the prepared main branch, or merge through a pull request if required. Wait for the [CI workflow](https://github.com/openvoxelmed/momo-torch/actions/workflows/ci.yml) to pass for the exact commit you intend to tag.

```bash
git switch main
git add CHANGELOG.md
git commit -m "Date the MoMo 0.1.1 release"
git push origin main
```

3. After CI passes, verify the local and remote commit IDs match the tested commit. Stop if they differ. Create the tag once.

```bash
git fetch origin
git rev-parse HEAD origin/main
git tag -a v0.1.1 -m "MoMo 0.1.1"
git push origin v0.1.1
```

4. Open [New GitHub Release](https://github.com/openvoxelmed/momo-torch/releases/new). Select the existing `v0.1.1` tag, title it **MoMo 0.1.1**, and paste the 0.1.1 changelog section. Leave **Set as a pre-release** unchecked. Save a draft if you want to stop here.
5. Click **Publish release** only when ready for public distribution. Follow [Publish to PyPI](https://github.com/openvoxelmed/momo-torch/actions/workflows/publish.yml). It checks the tag, builds and validates the packages, and tests installations on Python 3.11–3.13. Approve the `pypi` deployment if prompted. Only the final upload job can request the short-lived publishing credential.
6. Verify [momo-torch 0.1.1](https://pypi.org/project/momo-torch/0.1.1/) and run this check in a fresh virtual environment outside the repository.

```bash
python -m pip install "momo-torch==0.1.1"
python -c "import momo, importlib.metadata as m; print(m.version('momo-torch'), momo.__file__)"
```

## Troubleshooting

- If no workflow starts, verify the workflow file is present on the default branch and the release was published.
- For a publisher mismatch, compare the five values above with the GitHub run. Check the environment name and the workflow filename first. If no file was uploaded, correct the settings and rerun the failed job.
- If an upload partially succeeded, inspect the files on PyPI before retrying. Never move a published tag or try to overwrite a published file. For code changes, increment the version and create a new tag.
- For future releases, update the version, changelog, tag and verification command together. Reuse the same publisher while its settings match.

See [PyPI's first-publish guide](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/), [GitHub environments](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments) and [GitHub release management](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository).

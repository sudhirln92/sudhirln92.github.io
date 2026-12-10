# Sudhir Kumar — Zensical Personal Portfolio

This repository contains my personal portfolio website, built with
[Zensical](https://zensical.org/). It includes information about my work,
projects, and blog posts on data science and machine learning.

The site source and static assets are in [`docs/`](./docs/), and the site is
configured in [`zensical.toml`](./zensical.toml).

## Run locally

Requires Python 3.12 or later and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run zensical serve
```

To build the static site:

```bash
uv run zensical build
```

## Deployment

GitHub Actions builds and deploys the site to GitHub Pages when changes are
pushed to the `main` or `master` branch.
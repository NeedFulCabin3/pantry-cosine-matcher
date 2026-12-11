# Pantry Cosine Matcher

Quantify functional food substitutions using sparse feature matrices and cosine similarity across culinary roles, flavor profiles, dietary tags, and recipe contexts.

## Overview

Replacing an ingredient in a recipe often breaks the dish even when the flavor seems close. Swapping butter for a liquid oil changes solid structure and steam leavening; replacing cornstarch with a different binder alters sauce clarity and viscosity; adding an ingredient with a conflicting allergen profile creates real formulation risk.

Static swap lists miss nuance because they don't separate functional mechanics from flavor overlap or account for what else is already in the pot. `pantry-cosine-matcher` models each ingredient as a structured profile, projects attributes into sparse matrices, and ranks candidates using `sklearn.metrics.pairwise.cosine_similarity` alongside optional dietary constraints and co-occurring recipe context scoring.

## How It Works

1. **Corpus Ingestion & Validation:** Loads either the 30-item built-in `DEFAULT_CORPUS` or a user-supplied JSON file via `load_profiles_from_json`, normalizing text with `sanitize_text` to strip control characters, collapse whitespace, and standardize underscore tokens.
2. **Sparse Feature Construction:**
   - **Flavor & Context Space:** `TfidfVectorizer(ngram_range=(1, 2))` encodes `recipe_contexts` and `flavor_tags` into a `csr_matrix` so shared contexts and n-grams are weighted by inverse document frequency.
   - **Structural Space:** `CountVectorizer` encodes `functional_roles` and `flavor_tags` into separate sparse matrices; functional roles are multiplied by `1.5` and combined horizontally with `scipy.sparse.hstack` into a `csr_matrix`.
   - **Dietary Space:** `CountVectorizer` encodes `dietary_tags` into a `csr_matrix` to measure dietary alignment.
3. **Similarity & Context Scoring:** For a chosen target ingredient, `cosine_similarity` compares the target row against all candidate rows across the flavor, structural, and dietary matrices. If co-occurring recipe ingredients are provided, `_compute_recipe_context_boost` averages cosine similarity between each candidate and the valid context ingredients in the flavor matrix.
4. **Filtering & Ranking:** Optionally filters out candidates missing a required `dietary_tag`, blends normalized similarity weights with the recipe context boost, attaches shared roles and recipe contexts, and sorts results descending by `composite_score`.

## Key Features

- **Multi-Matrix Similarity Scoring:** Separates flavor/context similarity, structural/functional role compatibility, and dietary profile similarity instead of collapsing everything into one flat score.
- **Recipe-Context Aware Ranking:** Accepts comma-separated co-occurring recipe ingredients to reward candidates that fit alongside the other ingredients in the dish.
- **Dietary Tag Filtering:** Filters candidate substitutes by a required tag (such as `vegan` or `gluten_free`) while still computing `dietary_similarity`.
- **Custom JSON Corpus Loading:** Validates external JSON ingredient files with explicit type and structure checks and falls back safely to `DEFAULT_CORPUS` if loading fails.
- **Interactive Terminal Workflow:** Prompts for corpus source, target ingredient, optional recipe ingredients, dietary filter, similarity weights, and result count on each run, with `numpy` checks rejecting `NaN` or infinite weights.

## Tech Stack & Core Dependencies Breakdown

- **Python Target:** Python 3.10+ (uses `from __future__ import annotations`, frozen `@dataclass` definitions, and union type syntax `str | None`).
- **Standard Library:**
  - `dataclasses`: Immutable `IngredientProfile` and `SubstitutionResult` records for predictable state transfer.
  - `json` & `pathlib`: Safe file resolution, existence checks, and JSON decoding for external corpora.
  - `re` & `typing`: Input sanitization and interface typing.
- **Third-Party Packages:**
  - `scikit-learn`: Provides `TfidfVectorizer`, `CountVectorizer`, and `cosine_similarity` for sparse text/token vectorization and similarity computation.
  - `scipy` (used via `scipy.sparse`): Provides `csr_matrix` and `hstack` to assemble and slice sparse feature matrices without building dense arrays.
  - `numpy`: Used for weight array validation (`isnan`, `isinf`), normalization, and mean context similarity calculations.

## Environment & Web-Based Quick Start

Because all edits happen in the browser, you can open the repository in **GitHub Codespaces** (or edit files directly in the GitHub web editor and run in Codespaces).

1. **Launch GitHub Codespaces:** Open the repository on GitHub, select **Code** -> **Create codespace on main**, and wait for the container terminal to load.
2. **Create and Activate a Virtual Environment:**

    Using `venv`:
    ```bash
    python -m venv .venv
    source .venv/bin/activate
    ```
    Using uv:
    ```bash
    uv venv
    source .venv/bin/activate
    ```
    Using poetry:
    ```bash
    poetry init --no-interaction
    poetry add numpy scikit-learn scipy
    ```
3. **Install Dependencies:**
    ```bash
    pip install numpy scikit-learn scipy
    ```
4. **Environment Configuration (.env):** This script reads values interactively from input() and does not require environment variables at runtime. If you add local paths or settings later, keep a local .env file in the repository root (ignored by .gitignore) and avoid committing secrets.
5. **Run the Scoring Engine:**
    ```bash
    python main.py
    ```

## Repository Structure

```bash
pantry-cosine-matcher/
├── .github/
│   └── workflows/
│       └── ci.yml                       # Runs syntax, import, and scoring smoke checks on push/PR
├── .gitignore                           # Ignores Python bytecode, virtualenvs, and local artifacts
├── LICENSE                              # MIT open-source license
├── README.md                            # Architecture, setup, and usage documentation
└── recipe_substitutability_advanced.py  # Core scoring engine, JSON loader, and CLI prompts
```

## Realistic Roadmap

**[ ] Automated Unit & Property Tests (pytest):** Add tests covering JSON schema edge cases, weight normalization, dietary filtering, and recipe-context boosting so changes to vectorization or scoring stay verified.

**[ ] Role & Context Normalization Helpers:** Add optional synonym mapping for role and context names in JSON corpora so small naming differences between external datasets don't reduce match accuracy.

**[ ] Structured Logging & Non-Interactive CLI Flags:** Add optional command-line flags (argparse) alongside the interactive terminal prompts and structured logging output for scripted batch runs.

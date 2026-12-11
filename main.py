from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Iterable

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(frozen=True)
class IngredientProfile:
    """Represents an ingredient, its culinary roles, flavor/dietary traits, and contexts."""

    name: str
    functional_roles: tuple[str, ...]
    flavor_tags: tuple[str, ...]
    dietary_tags: tuple[str, ...] = field(default_factory=tuple)
    recipe_contexts: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class SubstitutionResult:
    """Detailed substitution score and explanation for a candidate ingredient."""

    candidate: str
    composite_score: float
    flavor_similarity: float
    structural_similarity: float
    dietary_similarity: float
    recipe_context_boost: float
    shared_roles: tuple[str, ...]
    shared_contexts: tuple[str, ...]
    dietary_tags: tuple[str, ...]


DEFAULT_CORPUS: tuple[IngredientProfile, ...] = (
    IngredientProfile(
        name="unsalted butter",
        functional_roles=("fat_richness", "emulsifier", "steam_leavening", "browning"),
        flavor_tags=("dairy", "creamy", "sweet_fatty"),
        dietary_tags=("vegetarian", "contains_dairy"),
        recipe_contexts=("butter_croissant_dough", "lemon_butter_pan_sauce", "shortbread_base"),
    ),
    IngredientProfile(
        name="ghee",
        functional_roles=("fat_richness", "high_smoke_browning", "moisture_carrier"),
        flavor_tags=("dairy", "nutty", "toasted_rich"),
        dietary_tags=("vegetarian", "contains_dairy"),
        recipe_contexts=("butter_croissant_dough", "spiced_lentil_dal", "seared_flatbread"),
    ),
    IngredientProfile(
        name="olive oil",
        functional_roles=("fat_richness", "emulsifier", "moisture_carrier"),
        flavor_tags=("fruity", "peppery", "savory_fatty"),
        dietary_tags=("vegan", "vegetarian", "gluten_free"),
        recipe_contexts=("lemon_butter_pan_sauce", "herb_vinaigrette", "roasted_root_glaze"),
    ),
    IngredientProfile(
        name="coconut oil",
        functional_roles=("fat_richness", "solid_structure", "moisture_carrier"),
        flavor_tags=("tropical", "sweet_fatty", "mild_nutty"),
        dietary_tags=("vegan", "vegetarian", "gluten_free"),
        recipe_contexts=("shortbread_base", "spiced_curry_base", "cocoa_ganache"),
    ),
    IngredientProfile(
        name="avocado oil",
        functional_roles=("fat_richness", "high_smoke_browning", "moisture_carrier"),
        flavor_tags=("neutral", "clean_finish", "mild_fatty"),
        dietary_tags=("vegan", "vegetarian", "gluten_free"),
        recipe_contexts=("roasted_root_glaze", "seared_flatbread", "herb_vinaigrette"),
    ),
    IngredientProfile(
        name="lard",
        functional_roles=("fat_richness", "solid_structure", "steam_leavening"),
        flavor_tags=("savory_fatty", "neutral", "clean_finish"),
        dietary_tags=("gluten_free", "pork"),
        recipe_contexts=("butter_croissant_dough", "seared_flatbread", "shortbread_base"),
    ),
    IngredientProfile(
        name="heavy cream",
        functional_roles=("emulsifier", "fat_richness", "viscosity_builder"),
        flavor_tags=("dairy", "creamy", "rich"),
        dietary_tags=("vegetarian", "contains_dairy", "gluten_free"),
        recipe_contexts=("lemon_butter_pan_sauce", "mushroom_veloute", "cocoa_ganache"),
    ),
    IngredientProfile(
        name="cashew cream",
        functional_roles=("emulsifier", "viscosity_builder", "plant_richness"),
        flavor_tags=("nutty", "creamy", "mild_sweet"),
        dietary_tags=("vegan", "vegetarian", "gluten_free", "contains_tree_nuts"),
        recipe_contexts=("mushroom_veloute", "spiced_curry_base", "cocoa_ganache"),
    ),
    IngredientProfile(
        name="coconut milk",
        functional_roles=("emulsifier", "viscosity_builder", "moisture_carrier"),
        flavor_tags=("tropical", "creamy", "mild_sweet"),
        dietary_tags=("vegan", "vegetarian", "gluten_free"),
        recipe_contexts=("spiced_curry_base", "cocoa_ganache", "spiced_lentil_dal"),
    ),
    IngredientProfile(
        name="sour cream",
        functional_roles=("emulsifier", "leavening_acid", "viscosity_builder"),
        flavor_tags=("dairy", "tangy", "creamy"),
        dietary_tags=("vegetarian", "contains_dairy", "gluten_free"),
        recipe_contexts=("mushroom_veloute", "tender_biscuit_crumb", "herb_dressing"),
    ),
    IngredientProfile(
        name="buttermilk",
        functional_roles=("leavening_acid", "tenderizer", "liquid_hydrator"),
        flavor_tags=("dairy", "tangy", "cultured"),
        dietary_tags=("vegetarian", "contains_dairy"),
        recipe_contexts=("tender_biscuit_crumb", "spiced_marinate_brine", "pancake_batter"),
    ),
    IngredientProfile(
        name="yogurt with lemon",
        functional_roles=("leavening_acid", "tenderizer", "emulsifier"),
        flavor_tags=("dairy", "tangy", "bright_acid"),
        dietary_tags=("vegetarian", "contains_dairy", "gluten_free"),
        recipe_contexts=("tender_biscuit_crumb", "spiced_marinate_brine", "herb_dressing"),
    ),
    IngredientProfile(
        name="apple cider vinegar",
        functional_roles=("leavening_acid", "tenderizer", "flavor_brightener"),
        flavor_tags=("fruity", "bright_acid", "tangy"),
        dietary_tags=("vegan", "vegetarian", "gluten_free"),
        recipe_contexts=("herb_vinaigrette", "spiced_marinate_brine", "tender_biscuit_crumb"),
    ),
    IngredientProfile(
        name="lemon juice",
        functional_roles=("flavor_brightener", "leavening_acid", "oxidation_guard"),
        flavor_tags=("citrus", "bright_acid", "clean_finish"),
        dietary_tags=("vegan", "vegetarian", "gluten_free"),
        recipe_contexts=("lemon_butter_pan_sauce", "herb_vinaigrette", "herb_dressing"),
    ),
    IngredientProfile(
        name="tamarind paste",
        functional_roles=("flavor_brightener", "paste_emulsifier", "moisture_carrier"),
        flavor_tags=("fruity", "tangy", "earthy_sweet"),
        dietary_tags=("vegan", "vegetarian", "gluten_free"),
        recipe_contexts=("spiced_lentil_dal", "spiced_curry_base", "savory_marinade"),
    ),
    IngredientProfile(
        name="cornstarch",
        functional_roles=("starch_thickener", "sheen_binder", "moisture_absorber"),
        flavor_tags=("neutral", "clean_finish"),
        dietary_tags=("vegan", "vegetarian", "gluten_free"),
        recipe_contexts=("fruit_compote_glaze", "stir_fry_velvet_sauce", "custard_fill"),
    ),
    IngredientProfile(
        name="arrowroot powder",
        functional_roles=("starch_thickener", "clear_gel_binder"),
        flavor_tags=("neutral", "light_finish"),
        dietary_tags=("vegan", "vegetarian", "gluten_free"),
        recipe_contexts=("fruit_compote_glaze", "clear_broth_reduction", "tart_filling"),
    ),
    IngredientProfile(
        name="tapioca starch",
        functional_roles=("starch_thickener", "sheen_binder", "elastic_binder"),
        flavor_tags=("neutral", "clean_finish"),
        dietary_tags=("vegan", "vegetarian", "gluten_free"),
        recipe_contexts=("fruit_compote_glaze", "tart_filling", "custard_fill"),
    ),
    IngredientProfile(
        name="potato starch",
        functional_roles=("starch_thickener", "moisture_absorber", "high_smoke_browning"),
        flavor_tags=("neutral", "clean_finish"),
        dietary_tags=("vegan", "vegetarian", "gluten_free"),
        recipe_contexts=("stir_fry_velvet_sauce", "clear_broth_reduction", "pancake_batter"),
    ),
    IngredientProfile(
        name="soy sauce",
        functional_roles=("umami_enhancer", "salinity_regulator", "maillard_booster"),
        flavor_tags=("fermented", "savory_umami", "salty"),
        dietary_tags=("vegan", "vegetarian", "contains_soy", "contains_gluten"),
        recipe_contexts=("stir_fry_velvet_sauce", "braised_mushroom_glaze", "savory_marinade"),
    ),
    IngredientProfile(
        name="miso paste",
        functional_roles=("umami_enhancer", "salinity_regulator", "paste_emulsifier"),
        flavor_tags=("fermented", "savory_umami", "earthy_sweet"),
        dietary_tags=("vegan", "vegetarian", "contains_soy"),
        recipe_contexts=("braised_mushroom_glaze", "savory_marinade", "miso_butter_sauce"),
    ),
    IngredientProfile(
        name="tamari",
        functional_roles=("umami_enhancer", "salinity_regulator", "maillard_booster"),
        flavor_tags=("fermented", "savory_umami", "salty"),
        dietary_tags=("vegan", "vegetarian", "contains_soy", "gluten_free"),
        recipe_contexts=("stir_fry_velvet_sauce", "braised_mushroom_glaze", "savory_marinade"),
    ),
    IngredientProfile(
        name="fish sauce",
        functional_roles=("umami_enhancer", "salinity_regulator", "liquid_hydrator"),
        flavor_tags=("fermented", "savory_umami", "salty"),
        dietary_tags=("gluten_free", "contains_fish"),
        recipe_contexts=("stir_fry_velvet_sauce", "savory_marinade", "clear_broth_reduction"),
    ),
    IngredientProfile(
        name="maple syrup",
        functional_roles=("sweetener", "liquid_hydrator", "maillard_booster"),
        flavor_tags=("toasted_rich", "mild_sweet", "nutty"),
        dietary_tags=("vegan", "vegetarian", "gluten_free"),
        recipe_contexts=("pancake_batter", "roasted_root_glaze", "shortbread_base"),
    ),
    IngredientProfile(
        name="honey",
        functional_roles=("sweetener", "moisture_carrier", "maillard_booster"),
        flavor_tags=("floral", "mild_sweet", "toasted_rich"),
        dietary_tags=("vegetarian", "gluten_free"),
        recipe_contexts=("roasted_root_glaze", "savory_marinade", "herb_vinaigrette"),
    ),
    IngredientProfile(
        name="date syrup",
        functional_roles=("sweetener", "paste_emulsifier", "maillard_booster"),
        flavor_tags=("earthy_sweet", "toasted_rich", "fruity"),
        dietary_tags=("vegan", "vegetarian", "gluten_free"),
        recipe_contexts=("roasted_root_glaze", "cocoa_ganache", "spiced_lentil_dal"),
    ),
    IngredientProfile(
        name="ground flaxseed",
        functional_roles=("viscosity_builder", "moisture_absorber", "plant_richness"),
        flavor_tags=("nutty", "mild_nutty", "earthy_sweet"),
        dietary_tags=("vegan", "vegetarian", "gluten_free"),
        recipe_contexts=("pancake_batter", "tart_filling", "custard_fill"),
    ),
    IngredientProfile(
        name="aquafaba",
        functional_roles=("emulsifier", "steam_leavening", "liquid_hydrator"),
        flavor_tags=("neutral", "light_finish"),
        dietary_tags=("vegan", "vegetarian", "gluten_free"),
        recipe_contexts=("pancake_batter", "cocoa_ganache", "miso_butter_sauce"),
    ),
    IngredientProfile(
        name="tomato paste",
        functional_roles=("umami_enhancer", "viscosity_builder", "maillard_booster"),
        flavor_tags=("savory_umami", "fruity", "tangy"),
        dietary_tags=("vegan", "vegetarian", "gluten_free"),
        recipe_contexts=("braised_mushroom_glaze", "spiced_lentil_dal", "spiced_curry_base"),
    ),
    IngredientProfile(
        name="tahini",
        functional_roles=("emulsifier", "fat_richness", "paste_emulsifier"),
        flavor_tags=("nutty", "toasted_rich", "creamy"),
        dietary_tags=("vegan", "vegetarian", "gluten_free", "contains_sesame"),
        recipe_contexts=("herb_dressing", "miso_butter_sauce", "spiced_lentil_dal"),
    ),
)


def sanitize_text(value: str) -> str:
    """Normalize whitespace and strip control characters from user input."""
    cleaned = re.sub(r"[\x00-\x1f\x7f]", "", value)
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def _normalize_str_tuple(raw: object, field_name: str) -> tuple[str, ...]:
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise ValueError(f"Field '{field_name}' must be a list of strings.")
    normalized = [sanitize_text(item) for item in raw]
    return tuple(token.replace(" ", "_") for token in normalized if token)


def load_profiles_from_json(json_path: str) -> list[IngredientProfile]:
    """Load and validate ingredient profiles from a JSON file."""
    path = Path(json_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"JSON file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, list) or not data:
        raise ValueError("JSON root must be a non-empty list of ingredient objects.")

    profiles: list[IngredientProfile] = []
    for index, entry in enumerate(data):
        if not isinstance(entry, dict):
            raise ValueError(f"Entry at index {index} must be a JSON object.")

        raw_name = entry.get("name")
        if not isinstance(raw_name, str) or not sanitize_text(raw_name):
            raise ValueError(f"Entry at index {index} is missing a valid 'name' string.")

        roles = _normalize_str_tuple(entry.get("functional_roles", []), "functional_roles")
        flavors = _normalize_str_tuple(entry.get("flavor_tags", []), "flavor_tags")
        dietary = _normalize_str_tuple(entry.get("dietary_tags", []), "dietary_tags")
        contexts = _normalize_str_tuple(entry.get("recipe_contexts", []), "recipe_contexts")

        profiles.append(
            IngredientProfile(
                name=sanitize_text(raw_name),
                functional_roles=roles,
                flavor_tags=flavors,
                dietary_tags=dietary,
                recipe_contexts=contexts,
            )
        )
    return profiles


class RecipeSubstitutabilityEngine:
    """Scores ingredient substitutions across sparse flavor, role, and dietary matrices."""

    def __init__(
        self,
        profiles: Iterable[IngredientProfile],
        flavor_weight: float = 0.35,
        structural_weight: float = 0.45,
        dietary_weight: float = 0.20,
    ) -> None:
        profile_list = list(profiles)
        if len(profile_list) < 2:
            raise ValueError("At least two IngredientProfile items are required for comparison.")

        weights = np.array([flavor_weight, structural_weight, dietary_weight], dtype=float)
        if np.any(np.isnan(weights)) or np.any(np.isinf(weights)) or np.any(weights < 0):
            raise ValueError("All weights must be finite non-negative numbers.")
        if float(np.sum(weights)) <= 0.0:
            raise ValueError("At least one similarity weight must be greater than zero.")

        norm_weights = weights / float(np.sum(weights))
        self.flavor_weight = float(norm_weights[0])
        self.structural_weight = float(norm_weights[1])
        self.dietary_weight = float(norm_weights[2])

        self.profiles: dict[str, IngredientProfile] = {}
        for p in profile_list:
            clean_name = sanitize_text(p.name)
            if clean_name:
                self.profiles[clean_name] = IngredientProfile(
                    name=clean_name,
                    functional_roles=p.functional_roles,
                    flavor_tags=p.flavor_tags,
                    dietary_tags=p.dietary_tags,
                    recipe_contexts=p.recipe_contexts,
                )

        if len(self.profiles) < 2:
            raise ValueError("At least two unique valid ingredients are required.")

        self.ingredient_names: list[str] = list(self.profiles.keys())
        self._name_to_idx: dict[str, int] = {
            name: idx for idx, name in enumerate(self.ingredient_names)
        }

        self._flavor_vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
        self._role_vectorizer = CountVectorizer(lowercase=True, token_pattern=r"[a-z0-9_]+")
        self._tag_vectorizer = CountVectorizer(lowercase=True, token_pattern=r"[a-z0-9_]+")
        self._diet_vectorizer = CountVectorizer(lowercase=True, token_pattern=r"[a-z0-9_]+")

        self.flavor_matrix: csr_matrix | None = None
        self.structural_matrix: csr_matrix | None = None
        self.dietary_matrix: csr_matrix | None = None
        self._fit()

    def _fit(self) -> None:
        flavor_docs = [
            " ".join((*p.recipe_contexts, *p.flavor_tags))
            for p in self.profiles.values()
        ]
        role_docs = [" ".join(p.functional_roles) for p in self.profiles.values()]
        tag_docs = [" ".join(p.flavor_tags) for p in self.profiles.values()]
        diet_docs = [" ".join(p.dietary_tags) for p in self.profiles.values()]

        self.flavor_matrix = self._flavor_vectorizer.fit_transform(flavor_docs).tocsr()
        roles_sparse = self._role_vectorizer.fit_transform(role_docs).tocsr()
        tags_sparse = self._tag_vectorizer.fit_transform(tag_docs).tocsr()
        self.dietary_matrix = self._diet_vectorizer.fit_transform(diet_docs).tocsr()

        # Weight functional roles higher than flavor tags to prioritize structural replacement fit.
        self.structural_matrix = hstack([roles_sparse * 1.5, tags_sparse], format="csr")

    def _compute_recipe_context_boost(
        self, candidate_name: str, recipe_ingredients: Iterable[str]
    ) -> float:
        """Compute average cosine similarity between a candidate and co-occurring recipe items."""
        if self.flavor_matrix is None:
            return 0.0

        valid_indices = [
            self._name_to_idx[sanitize_text(item)]
            for item in recipe_ingredients
            if sanitize_text(item) in self._name_to_idx and sanitize_text(item) != candidate_name
        ]
        if not valid_indices:
            return 0.0

        cand_idx = self._name_to_idx[candidate_name]
        sims = cosine_similarity(
            self.flavor_matrix[cand_idx], self.flavor_matrix[valid_indices]
        ).ravel()
        return float(np.mean(sims)) if sims.size > 0 else 0.0

    def recommend(
        self,
        target_ingredient: str,
        top_k: int = 5,
        required_dietary_tag: str | None = None,
        recipe_context_ingredients: Iterable[str] = (),
        context_boost_weight: float = 0.15,
    ) -> list[SubstitutionResult]:
        """Rank candidate substitutes using cosine similarity and optional recipe/dietary filters."""
        normalized_target = sanitize_text(target_ingredient)
        if normalized_target not in self._name_to_idx:
            raise KeyError(f"Ingredient '{target_ingredient}' was not found in the corpus.")

        if (
            self.flavor_matrix is None
            or self.structural_matrix is None
            or self.dietary_matrix is None
        ):
            raise RuntimeError("Sparse matrices are not initialized.")

        normalized_diet = sanitize_text(required_dietary_tag) if required_dietary_tag else ""
        target_idx = self._name_to_idx[normalized_target]
        target_profile = self.profiles[normalized_target]

        flavor_sims = cosine_similarity(
            self.flavor_matrix[target_idx], self.flavor_matrix
        ).ravel()
        structural_sims = cosine_similarity(
            self.structural_matrix[target_idx], self.structural_matrix
        ).ravel()
        dietary_sims = cosine_similarity(
            self.dietary_matrix[target_idx], self.dietary_matrix
        ).ravel()

        results: list[SubstitutionResult] = []
        for idx, candidate_name in enumerate(self.ingredient_names):
            if idx == target_idx:
                continue

            candidate_profile = self.profiles[candidate_name]
            if normalized_diet and normalized_diet not in candidate_profile.dietary_tags:
                continue

            f_sim = float(flavor_sims[idx])
            s_sim = float(structural_sims[idx])
            d_sim = float(dietary_sims[idx])
            ctx_boost = self._compute_recipe_context_boost(
                candidate_name, recipe_context_ingredients
            )

            base_score = (
                (self.flavor_weight * f_sim)
                + (self.structural_weight * s_sim)
                + (self.dietary_weight * d_sim)
            )
            composite = base_score + (context_boost_weight * ctx_boost)

            shared_roles = tuple(
                sorted(set(target_profile.functional_roles) & set(candidate_profile.functional_roles))
            )
            shared_contexts = tuple(
                sorted(set(target_profile.recipe_contexts) & set(candidate_profile.recipe_contexts))
            )

            results.append(
                SubstitutionResult(
                    candidate=candidate_name,
                    composite_score=round(composite, 4),
                    flavor_similarity=round(f_sim, 4),
                    structural_similarity=round(s_sim, 4),
                    dietary_similarity=round(d_sim, 4),
                    recipe_context_boost=round(ctx_boost, 4),
                    shared_roles=shared_roles,
                    shared_contexts=shared_contexts,
                    dietary_tags=candidate_profile.dietary_tags,
                )
            )

        results.sort(key=lambda item: item.composite_score, reverse=True)
        return results[:top_k]


def prompt_corpus_source() -> list[IngredientProfile]:
    """Allow user to use built-in corpus or supply a JSON file path in the terminal."""
    choice = sanitize_text(
        input("\nLoad corpus from JSON file? Enter path or press Enter for built-in (30 items): ")
    )
    if not choice:
        return list(DEFAULT_CORPUS)

    try:
        loaded = load_profiles_from_json(choice)
        print(f"Loaded {len(loaded)} valid ingredient profiles from '{choice}'.")
        return loaded
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"Could not load custom JSON ({exc}). Falling back to built-in corpus.")
        return list(DEFAULT_CORPUS)


def prompt_target_ingredient(available_names: list[str]) -> str:
    """Prompt until a valid target ingredient is entered."""
    print("\nAvailable ingredients:")
    print(", ".join(available_names))
    available_set = set(available_names)

    while True:
        cleaned = sanitize_text(input("\nEnter target ingredient to substitute: "))
        if not cleaned:
            print("Target ingredient cannot be empty.")
            continue
        if cleaned not in available_set:
            print("Ingredient not found. Please select one from the list above.")
            continue
        return cleaned


def prompt_recipe_context(available_names: list[str]) -> list[str]:
    """Optionally capture co-occurring recipe ingredients to contextualize substitution scores."""
    raw = input(
        "Optional recipe ingredients (comma-separated, e.g., lemon juice, garlic) or Enter to skip: "
    ).strip()
    if not raw:
        return []

    available_set = set(available_names)
    matched: list[str] = []
    for piece in raw.split(","):
        item = sanitize_text(piece)
        if item in available_set and item not in matched:
            matched.append(item)
    return matched


def prompt_dietary_filter() -> str | None:
    """Optionally filter candidates by a dietary tag."""
    raw = sanitize_text(
        input(
            "Optional required dietary tag (e.g., vegan, gluten_free, vegetarian) or Enter for any: "
        )
    )
    return raw if raw else None


def prompt_float(label: str, default_val: float) -> float:
    """Prompt for a finite non-negative float with default fallback."""
    while True:
        raw = input(f"{label} [default {default_val}]: ").strip()
        if raw == "":
            return default_val
        try:
            val = float(raw)
        except ValueError:
            print("Enter a valid numeric value.")
            continue
        if np.isnan(val) or np.isinf(val) or val < 0.0:
            print("Value must be a finite number zero or greater.")
            continue
        return val


def prompt_top_k(max_items: int, default_k: int = 5) -> int:
    """Prompt for the number of top recommendations to display."""
    upper = max(1, max_items)
    default_safe = min(default_k, upper)
    while True:
        raw = input(f"Top substitutes to show (1-{upper}) [default {default_safe}]: ").strip()
        if raw == "":
            return default_safe
        try:
            k = int(raw)
        except ValueError:
            print("Enter a whole integer.")
            continue
        if 1 <= k <= upper:
            return k
        print(f"Enter a number between 1 and {upper}.")


def main() -> None:
    """Run an interactive terminal session for advanced ingredient substitutability scoring."""
    print("=== Advanced Recipe Substitutability Scoring Engine ===")

    profiles = prompt_corpus_source()
    available_names = sorted(sanitize_text(p.name) for p in profiles if sanitize_text(p.name))
    target = prompt_target_ingredient(available_names)
    recipe_context = prompt_recipe_context(available_names)
    dietary_filter = prompt_dietary_filter()

    flavor_w = prompt_float("Flavor & recipe-context similarity weight", 0.35)
    structural_w = prompt_float("Structural & functional role similarity weight", 0.45)
    dietary_w = prompt_float("Dietary profile similarity weight", 0.20)
    top_k = prompt_top_k(max_items=max(1, len(available_names) - 1), default_k=5)

    try:
        engine = RecipeSubstitutabilityEngine(
            profiles=profiles,
            flavor_weight=flavor_w,
            structural_weight=structural_w,
            dietary_weight=dietary_w,
        )
        results = engine.recommend(
            target_ingredient=target,
            top_k=top_k,
            required_dietary_tag=dietary_filter,
            recipe_context_ingredients=recipe_context,
        )
    except (ValueError, KeyError, RuntimeError) as exc:
        print(f"Error computing substitutions: {exc}")
        return

    if not results:
        print(f"\nNo matching candidates found for '{target}' with dietary filter '{dietary_filter}'.")
        return

    print(f"\nTop {len(results)} substitutes for '{target}':")
    print("=" * 78)
    for rank, item in enumerate(results, start=1):
        roles = ", ".join(item.shared_roles) if item.shared_roles else "none"
        contexts = ", ".join(item.shared_contexts) if item.shared_contexts else "none"
        dietary = ", ".join(item.dietary_tags) if item.dietary_tags else "none"
        print(
            f"{rank}. {item.candidate.title()} | Score: {item.composite_score:.4f} "
            f"[Flavor: {item.flavor_similarity:.4f} | Structural: {item.structural_similarity:.4f} "
            f"| Dietary: {item.dietary_similarity:.4f} | Context Boost: {item.recipe_context_boost:.4f}]"
        )
        print(f"   Shared roles    : {roles}")
        print(f"   Shared contexts : {contexts}")
        print(f"   Dietary tags    : {dietary}")


if __name__ == "__main__":
    main()
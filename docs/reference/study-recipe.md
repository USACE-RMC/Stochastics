# Study resolvers and the study recipe

`stochastics.recipe.study` holds what a storm-transposition study's options mean for a run: the resolvers of its domain,
arrivals, parent and uncertainty, and the composer that turns a finished study arm's products into a routed recipe.
The guide is [From a finished study to a routed recipe](../guides/study-recipe.md); the bundle's layout is
[contracts Section 50](../contracts.md#50-study-bundle-input-layout), the recipe's record
[Section 51](../contracts.md#51-composed-study-recipe-stochasticsrecipestudy-recipe-10) and the design document it
restores [Section 52](../contracts.md#52-site-mixture-design-document).

- `read_study_bundle` loads a bundle into a `StudyBundle` and checks its files against each other.
- `study_catalog` is the catalog of a bundle's law: weighted by season, at the study's rate, with its temperature.
- `subbasin_axes` gives the site mixture its severity axes, one sub-basin at a time.
- `compose_study_recipe` composes one arm, SOP v1 or SOP v2, as naive Monte Carlo or importance sampling, and returns
  a `StudyRecipe`: the recipe, its routed view and the record both carry.

The composition draws no stream of its own: every decision is made by `generate_sst_fixed_quota`,
`lay_poisson_years`, `with_temperature`, `lay_cells` and `add_initial_conditions`, in that order.

::: stochastics.recipe.study

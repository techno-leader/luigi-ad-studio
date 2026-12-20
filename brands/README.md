# Brand packs

Everything that belongs to one brand, its products or its markets lives here as data, never in Luigi's code (Ravindra,
7 Dec 2026: "all the brand related things and guidelines should be kept at separate files so it can work for different
any product any brand"). A new brand, product, market or language is a new or changed file, not a code change.
`tests/test_brand_data_guard.py` fails if a brand or product name from these packs appears in Luigi's code.

Luigi reads packs from, in order (the first folder that has a file wins, file by file):

1. the folders in `LUIGI_BRANDS` (separated by `:`)
2. `<workspace>/brand_packs/` (the project's workspace, carried by its policy as `brands_root`; `LUIGI_WORKSPACE` for
   edit capabilities run on their own; the workspace's `brands/` folder holds the older brand bibles)
3. this folder (in a source checkout only: an installed Luigi has no copy of it, so its packs come from 1 or 2)

A project names its brand (`project.brand`), its market (`brief.market`, a code or a country name: GB and United
Kingdom are `uk`, from `_common/countries.json`) and its language (`brief.language`, default `en`). A house brand names
its `parent` and inherits the parent's names and claims; its markets are its own unless its `brand.json` says
`"markets_from_parent": true`. A country with no market entry is served by the brand's `global` market when it has one. A project with no brand, or a brand with no pack, gets no brand's names (and the critic
says in yellow that no pack was found). A product's full name in `products.json` is an accepted way to write the name
it starts with ("Serolia Pro Periorbital Eyemulsion" for "Serolia PRO"); a name entry may list more in `also`.

## Setup and fetching packs

`luigi init` asks whether to include the brand packs that ship with Luigi (`--brand-packs yes` or `no` answers without
asking). Yes copies them into `<workspace>/brand_packs/`; no leaves that folder with a `.no_shipped_packs` marker, so
this folder is not read for that workspace either. Either way `luigi brand fetch` copies them in later: `--update`
writes newer copies over the ones there (files only the workspace has stay), `--from <folder>` takes packs from
another folder, `--only <id>,<id>` takes some (with their parent brands). A brand name matches its pack whatever its
punctuation ("A.Name" is "A Name"), and a house brand with no logo rule places its logo by its parent's rule.

`--update` first keeps a copy of each pack it replaces in `<workspace>/brand_packs_backups/<id>-<time>/` and prints
where. Every pack id, a parent named in `brand.json` included, must be a plain id (letters, digits, `_`, `.`, `-`) of
a folder in the source; nothing is written outside `brand_packs/`, and links inside a pack are not copied. A
workspace's logo rule, end card and transition stripes read that workspace's packs (the `brands_root` parameter of
`product`, `sting` and `transition`, which the render job fills in). An id never ends in a dot or a space, and a pack whose
`brand.json` names another id is fetched under its folder's name, with a warning. Two updates in the same second each keep
their own backup.

## Files of a pack (`brands/<id>/`)

| File | What it holds | Made by |
|---|---|---|
| `brand.json` | `name`, `parent`, `languages`, `logo` (where the logo may sit), `logo_in_ads` (`own: false`: ads carry the parent brand's logo, never this brand's; the end card and sting then refuse another brand's logo or a file named for this brand), `policy` (duration, CTA, forbidden words and claims, captions, music), `store_match` and `store_markets` (how store registry rows map to this brand and its markets) | hand |
| `names.json` | `names`: each name as written on screen (`name`), what is matched when a word is often not said (`match`, `the`), and how speech recognition mishears it, per language (`heard: {"en": [...]}`) | hand |
| `products.json` | each product: sizes, `facts` (`natural_100`, `vegan`, `natural_origin`; per market where the source differs by country), `usage`, `can` and `cannot` (the claims it may and may not make, word for word), the source row | `scripts/brand_ingest.py products` |
| `claims.json` | `rules`: patterns per language that a line must not match (`products` limits a rule to cuts naming one of them, `markets` to those markets), with `severity` (`stop` fails the cut, `watch` shows it in yellow for a person) and the `source`; `facts`: a phrase that is only true of a product whose fact says so | hand, from the claims documents |
| `markets.json` | per market id: its `stores` (from the store registry), `public_url` (the address shown on screen; empty until known), `languages` | `scripts/brand_ingest.py stores`, then hand |

`_common/countries.json` maps country names in source documents to market codes. Language data (word lists, opening and
closing lines, sentence ends) is in `luigi/lang/<code>.json`, not here: it does not belong to a brand.

## Sources

The brand packs themselves are not in this repository: put your own in `brands/<id>/`, in `LUIGI_BRANDS` or in
`<workspace>/brand_packs/`. `scripts/brand_ingest.py` builds `products.json` and `markets.json` from a claims workbook
and a store export.

# Plan d'implémentation : base commune et extensions

Pour les agents de code. Lire `AGENTS.md` en entier d'abord : ses règles priment sur ce plan.
Format détaillé des features : `data/README-pooled.md` (`data/README-grids.md` est identique).

## 1. Mode d'emploi

- Suivre les étapes dans l'ordre de la section 6. Une étape est finie quand ses critères d'acceptation passent.
- Un commit par étape, message d'une ligne `type: description`, sans signature. Jamais de `git push`.
- Branches : `lylian/base-commune` pour les étapes 0 à 7, puis une branche par extension.
- Les signatures de la section 4 sont des contrats entre étapes. Si l'une d'elles ne convient pas, s'arrêter et le dire au lieu de la contourner.
- Les features ne sont que sur la VM. Sur le PC, tout se teste sur l'arbre factice de l'étape 2.

**Points d'arrêt, accord humain obligatoire :**

| Quand | Quoi |
|---|---|
| Avant de créer `configs/class_groups.yaml` | Validation de l'annexe A par Lylian et Fouad |
| Avant tout sweep ou run de plus de 15 min | Accord explicite, avec la durée donnée par `--estimate` |

Déjà validés par Lylian le 24/12/2026 : l'ajout de `pyyaml` et le protocole de la section 5.

## 2. Architecture

Les backbones sont gelés et leurs sorties déjà extraites : **aucun code ne charge DINOv3 ou V-JEPA**. Dans ce repo, « l'architecture » d'un encodeur est sa branche de lecture (`EncoderSpec` + `FeatureSet`), qui produit un tenseur `[B, T, D]`. Tout ce qui suit est partagé.

```
dinov3      image par image      [16, D] ─┐
dinov3_cls  CLS par image        [16, D] ─┤
vjepa_img   image par image      [16, D] ─┼─ Standardizer ─ tête(x, times) ─ logits ─ métriques
vjepa       clip de 16 frames    [ 8, D] ─┘
```

| Encodeur | Fichier `orig` | T | `reverse` / `shuffle` / `stride` |
|---|---|---|---|
| `dinov3` | `dinov3_frame` | 16 | calculés à la volée |
| `dinov3_cls` | `dinov3_frame_cls` | 16 | calculés à la volée |
| `vjepa_img` | `vjepa_img_frame` | 16 | calculés à la volée |
| `vjepa` | `vjepa_clip` | 8 | fichiers `vjepa_clip_rev`, `vjepa_clip_shuf`, `vjepa_clip_stride` (T = 4) |

`vjepa_img` est le témoin entre les deux modèles : mêmes poids que `vjepa`, mais aucune interaction entre frames.

Position temporelle de chaque token (`times`, en unités de frame), à passer aux têtes :

| | `orig`, `reverse`, `shuffle` | `stride` |
|---|---|---|
| Encodeurs par image | `t` pour t = 0..15 | `2t` pour t = 0..7 |
| `vjepa` | `2j + 0.5` pour j = 0..7 | `4j + 1` pour j = 0..3 |

`times` décrit la position dans l'entrée, pas l'instant d'origine : il est donc le même pour `orig`, `reverse` et `shuffle`.

## 3. Arborescence

```
src/
  paths.py         racine RECVIS_DATA, chemins des splits et des features
  config.py        dataclasses, lecture YAML, surcharges --set
  encoders.py      EncoderSpec et registre ENCODERS
  permutations.py  reverse / shuffle / stride
  data.py          FeatureSet, Standardizer, split interne
  groups.py        lecture et validation de class_groups.yaml
  heads.py         têtes et build_head
  training.py      fit / predict, sans E/S
  metrics.py       fonctions pures sur (logits, y)
  runs.py          écriture de results/<run_id>/
  train.py         CLI : un run
  sweep.py         CLI : recherche LR x WD, puis runs finaux
  grids.py         étape 10 : réduction 2x2
  report.py        étape 11 : tableaux et figures
scripts/           make_fake_data.py, check_data.py
configs/           class_groups.yaml, baseline.yaml, heads.yaml, order.yaml, grids.yaml
tests/
```

Une config décrit une expérience ; l'encodeur et la tête se surchargent en ligne de commande. Le même fichier sert ainsi aux deux modèles, ce qui garantit un protocole identique.

## 4. Contrats

```python
# encoders.py
Variant = Literal["orig", "reverse", "shuffle", "stride"]

@dataclass(frozen=True)
class EncoderSpec:
    name: str
    files: dict[Variant, str]   # encodeurs par image : seulement "orig"
    offline: bool               # True : variantes calculées depuis "orig"
    def times(self, variant: Variant) -> Tensor: ...

ENCODERS: dict[str, EncoderSpec]

# permutations.py : temps en dimension 1, dimensions suivantes quelconques
def apply_variant(x: Tensor, variant: Variant, perm: Tensor | None) -> Tensor: ...

# data.py
class FeatureSet:               # seul endroit qui connaît la différence DINOv3 / V-JEPA
    y: Tensor                   # [N]
    video_id: Tensor            # [N]
    dim: int                    # lu dans le fichier, jamais en dur
    def tokens(self, variant: Variant) -> int: ...
    def get(self, idx: Tensor, variant: Variant) -> Tensor: ...   # [B, T, D] float32

def load_split(encoder: str, size: str, split: str,
               variants: Sequence[Variant], device: torch.device) -> FeatureSet: ...
def inner_split(y: np.ndarray, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]: ...

class Standardizer:             # moyenne / écart-type par dimension, sur (N, T)
    @classmethod
    def fit(cls, fs: FeatureSet, rows: Tensor) -> "Standardizer": ...
    def __call__(self, x: Tensor) -> Tensor: ...

# heads.py
def build_head(name: str, dim: int, tokens: int, num_classes: int, **kw) -> nn.Module: ...
# forward(x: [B, T, D], times: [T]) -> [B, num_classes]
def count_params(m: nn.Module) -> int: ...

# training.py : ne connaît ni les fichiers ni la tâche
def fit(head: nn.Module, batch_fn: Callable[[Tensor], tuple[Tensor, Tensor]],
        n: int, times: Tensor, cfg: OptimConfig, seed: int) -> list[float]: ...
def predict(head: nn.Module, fs: FeatureSet, rows: Tensor, variant: Variant,
            std: Standardizer, times: Tensor) -> Tensor: ...      # logits sur CPU
```

**Pièges à respecter :**

- `vjepa_clip_rev` est déjà en ordre inversé. **Ne pas le retourner** : il se donne tel quel à la tête.
- Un fichier train pooled pèse 4,15 Go en float16 (ViT-B, T = 16) et 5,53 Go en ViT-L. Le garder en float16 et caster **par batch** ; ne jamais appeler `.float()` sur tout le tenseur. Le `Standardizer` se calcule aussi par blocs.
- Pour les encodeurs par image, calculer les variantes par batch dans `get`, sans dupliquer le tenseur.
- Toute moyenne NumPy sur du float16 se fait avec `dtype=np.float32`.
- Avec PyYAML, `1e-3` est lu comme une chaîne ; écrire `1.0e-3`. Les dataclasses vérifient les types et refusent les clés inconnues.

## 5. Protocole (validé)

| Élément | Valeur | Raison |
|---|---|---|
| Normalisation | Standardizer ajusté sur `orig`, lignes d'entraînement uniquement | Les deux encodeurs n'ont pas la même échelle |
| Optimiseur | AdamW, cosine jusqu'à 0, 30 epochs, batch 1024 | Identique pour tous |
| Recherche | LR {1e-4, 3e-4, 1e-3, 3e-3, 1e-2} x WD {1e-3, 1e-1} | Même grille pour chaque couple encodeur-tête |
| Split interne | 10 % du train, stratifié par classe, seed 0, fixe | Sélection sans toucher à la val |
| Sélection | Top-1 interne à la dernière epoch, sans early stopping | Un seul critère |
| Runs finaux | Entraînement sur tout le train, seeds {0, 1, 2}, évaluation sur la val | Moyenne et écart-type |
| T des têtes | Natif : 16 pour les images, 8 pour `vjepa` | Donne toute l'information à DINOv3 ; un écart restant ne vient pas d'une perte de frames |

- Si le meilleur LR ou WD tombe au bord de la grille, élargir la grille **pour tous les encodeurs**.
- `fit: inner` n'ouvre jamais un fichier de la val ; seul `fit: full` le fait.

### Définition des métriques

- **Top-1 par groupe** : argmax sur les 174 classes, moyenne sur les clips dont le label est dans le groupe.
- **Accuracy intra-paire** : pour une paire (a, b), argmax restreint aux logits a et b, puis moyenne des deux rappels. Score du groupe = moyenne sur les paires. Hasard = 50 %.
- **Clip inversé vers partenaire** : sur les clips `reverse` de G1 et G2, taux de prédiction de la partenaire. Donner deux versions, `argmax` (174 classes) et `within_pair` (deux logits), avec les mêmes taux sur `orig` comme référence.

**Deux notions de partenaire dans G2.** Une vidéo inversée de « pousser de gauche à droite » montre l'objet aller de droite à gauche avec la main du même côté : elle ressemble à « **tirer** de droite à gauche ». La partenaire temporelle n'est donc pas la partenaire miroir. L'intra-paire utilise `pairs` ; le taux d'inversion utilise `reverse_partner`, qui vaut la paire par défaut (annexe A).

### Format de `metrics.json`

```json
{
  "run_id": "...", "task": "classification", "encoder": "dinov3", "size": "vitb",
  "head": "mean", "n_params": 133806, "seed": 0, "fit": "full", "train_variant": "orig",
  "lr": 0.001, "weight_decay": 0.1, "final_loss": 0.0, "seconds": 0.0,
  "eval": {
    "split": "val", "n": 24777,
    "variants": {
      "orig": {
        "top1": 0.0,
        "groups": {"G1": {"top1": 0.0, "n": 0}},
        "pairs": {"G1": {"acc": 0.0, "per_pair": [0.0]}},
        "to_partner": {"G1": {"argmax": 0.0, "within_pair": 0.0}},
        "per_class": {"correct": [0], "count": [0]}
      }
    }
  }
}
```

`run_id` = `<name>-<encoder>-<size>-<head>-<variante train>-s<seed>-<horodatage>`. Un dossier existant n'est jamais écrasé. Hors `--debug`, refuser de lancer si `git status --porcelain -uno` n'est pas vide. Les runs de debug vont dans `results/debug-*`, ignoré par git.

## 6. Étapes

Les étapes 0 à 7 sont la base commune. Ensuite, 8, 9 et 10 sont indépendantes et peuvent avancer en parallèle ; 11 vient en dernier.

### Étape 0 : hygiène du repo
- `.gitignore` : retirer `uv.lock` (`AGENTS.md` l'exige versionné) ; ajouter `*.npy`, `*.npz`, `*.pt`, `cache/`, `logs/`, `results/debug-*`, `__pycache__/`.
- `pyproject.toml` : `[tool.pytest.ini_options]` avec `pythonpath = ["."]` et `testpaths = ["tests"]`. Créer `src/__init__.py`.
- **Accepté si** `uv sync` passe et si `git ls-files` contient `uv.lock`.
- Commit : `chore: configuration du repo`

### Étape 1 : config, chemins, écriture des runs
- `uv add pyyaml`, puis `config.py`, `paths.py`, `runs.py`, `configs/baseline.yaml`.
- `paths.py` : erreur explicite si `RECVIS_DATA` est absente. `splits/` est cherché à la racine, puis dans `ssv2_features_pooled/` (le README le place dans chaque archive).
- **Accepté si** les tests couvrent : clé inconnue refusée, LR lu comme chaîne refusé, `--set optim.lr=3.0e-3` appliqué, dossier de run existant non écrasé, arbre git modifié refusé hors debug.
- Commit : `feat: config, chemins et écriture des runs`

### Étape 2 : données factices, branches DINOv3 et V-JEPA
- `scripts/make_fake_data.py --out DIR` selon l'annexe B, puis `encoders.py`, `permutations.py`, `data.py`.
- `scripts/check_data.py`, en lecture seule, à lancer sur la VM. Il vérifie : formes et dtypes, `label` et `video_id` égaux au CSV ligne à ligne, `perm` égal à `np.random.default_rng(video_id).permutation(16)`, absence de NaN et d'inf sur un échantillon, présence de tous les templates de `class_groups.yaml`, et moyenne spatiale des grilles proche des features pooled à `train_row` / `val_row` (cosinus > 0,999).
- **Accepté si** :
  - sur `x[n, t] = t`, reverse donne 15..0, shuffle donne `perm`, stride donne 0, 2, ..., 14 ;
  - `FeatureSet.get` renvoie du float32 et la bonne forme pour les 4 encodeurs et les 4 variantes ;
  - `vjepa` + `reverse` renvoie exactement le contenu de `vjepa_clip_rev` ;
  - le split interne est disjoint, stratifié, et identique d'un appel à l'autre ;
  - `check_data.py` passe sur l'arbre factice.
- Commit : `feat: chargement des features DINOv3 et V-JEPA`

### Étape 3 : groupes de classes
- `groups.py` : relie les templates aux indices de `labels.json` après suppression des crochets. Erreur si un template est introuvable, si deux groupes se recoupent ou si `reverse_partner` n'est pas une involution.
- Le code et ses tests se font tout de suite avec un YAML de test. Créer `configs/class_groups.yaml` **seulement après validation de l'annexe A** ; il est ensuite figé.
- Faire lire ce fichier à `make_fake_data` : ses templates remplacent les noms génériques, et les paires factices suivent `reverse_partner`. Remplacer le contrôle provisoire de `check_data.py` par celui de `groups.py`.
- Commit : `feat: groupes de classes`

### Étape 4 : têtes
Toutes prennent `(x, times)`. Nombre de paramètres attendu pour 174 classes :

| Tête | Description | Voit l'ordre | D = 768 | D = 1024 |
|---|---|---|---|---|
| `mean` | moyenne temporelle, linéaire | non | 133 806 | 178 350 |
| `halves` | moyennes des deux moitiés concaténées, linéaire | oui | 267 438 | 356 526 |
| `concat` | T tokens concaténés, linéaire | oui | 2 138 286 (T = 16), 1 069 230 (T = 8) | 2 850 990, 1 425 582 |
| `conv1d` | projection d = 344, 2 Conv1d résiduelles (noyau 3), moyenne, linéaire | oui | 1 035 270 | 1 123 334 |
| `gru` | GRU h = 304, dernier état, linéaire | oui | 1 032 558 | 1 266 030 |
| `attn_nopos` | projection d = 256, token requête, 1 couche Transformer pre-norm (4 têtes, FFN 4d, dropout 0,1), LayerNorm, linéaire | non | 1 032 110 | 1 097 646 |
| `attn_pos` | idem + encodage sinusoïdal de `times` après la projection | oui | 1 032 110 | 1 097 646 |

- `halves` est la comparaison la plus propre : linéaire, sensible à l'ordre, même taille quel que soit T.
- `attn_nopos` et `attn_pos` ont exactement le même nombre de paramètres : leur écart isole l'effet de l'ordre.
- `attn_nopos` peut dépasser `mean` sans voir l'ordre, grâce à des statistiques d'ensemble comme la covariance entre frames. **Son gain sur `mean` ne prouve rien sur l'ordre.**
- `concat` a un T fixe : lever une erreur claire si T change (cas de `stride`).
- **Accepté si** le tableau ci-dessus est vérifié par test, si les logits de `mean` et `attn_nopos` (mode eval) sont invariants à toute permutation à 1e-5 près, et si les autres têtes ne le sont pas.
- Commit : `feat: têtes temporelles`

### Étape 5 : métriques
- `metrics.py`, fonctions pures. Ajouter `paired_bootstrap(correct_a, correct_b, n_boot, seed)`, qui renvoie la différence et son intervalle à 95 %.
- **Accepté si** chaque métrique est testée sur un petit cas calculé à la main, dont une paire déséquilibrée et un `reverse_partner` différent de la paire.
- Commit : `feat: métriques par groupe et par paire`

### Étape 6 : entraînement et CLI
- `training.py`, `train.py`. `--debug` : 2 000 clips au plus, 1 epoch.
- Écrire aussi `preds.npz` (classe prédite par clip et par variante, ignoré par git), nécessaire au bootstrap apparié.
- `eval_variants` : une variante non supportée par la tête est notée `null` dans `metrics.json`, avec un avertissement.
- **Accepté si**, sur données factices, avec un entraînement court :

| Encodeur, tête | Intra-paire `orig` | `reverse` vers partenaire (`within_pair`) |
|---|---|---|
| `dinov3`, `mean` | entre 0,40 et 0,60 | identique au taux sur `orig` |
| `dinov3`, `halves` et `attn_pos` | > 0,95 | > 0,95 |
| `vjepa`, `mean` | > 0,95 | > 0,95 |

- Et aussi : un run `fit: inner` réussit quand le dossier `val/` est supprimé ; deux runs CPU de même seed donnent les mêmes logits.
- Commit : `feat: entraînement et évaluation`

### Étape 7 : sweep et baseline
```bash
uv run python -m src.sweep --config configs/baseline.yaml --encoders dinov3,dinov3_cls,vjepa_img,vjepa --heads mean --estimate
```
- `--estimate` mesure une epoch par couple encodeur-tête, affiche la durée totale prévue et s'arrête.
- Sans option : recherche LR x WD sur le split interne, features chargées une seule fois par encodeur ; tous les scores et le choix sont écrits dans `results/`. Avec `--final` : 3 seeds à partir de ce choix.
- **Accepté si** le sweep complet passe sur données factices.
- Sur la VM, dans l'ordre : `check_data.py`, un run `--debug`, `--estimate`, puis **arrêt pour accord**.
- Commit : `feat: sweep et baseline linéaire`

### Étape 8 : extension 1, têtes temporelles (Fouad)
- Hypothèse testée : l'écart vient d'un pooling qui ignore l'ordre.
- `configs/heads.yaml`, 7 têtes x {`dinov3`, `vjepa_img`, `vjepa`}, évaluées sur les 4 variantes.
- Comparer aussi `vjepa` avec chaque tête : si les deux modèles gagnent autant, l'écart ne vient pas du pooling.
- Ablation : DINOv3 à T = 8 par moyenne des frames 2j et 2j+1, pour aligner T sur V-JEPA.
- Commit : `feat: extension 1, têtes temporelles`

### Étape 9 : extension 2, ordre des frames (Lylian)
**a. Permutations.** Têtes de l'étape 4 entraînées sur `orig`, évaluées sur les 4 variantes (réutiliser les runs de l'étape 8 s'ils existent) ; puis entraînées et évaluées sur la même variante. Les deux protocoles sont à séparer dans les tableaux : le premier mesure la dépendance de la tête à l'ordre, le second l'information qui reste.

**b. Classifieur d'ordre.** `task: order`, 2 classes, `orig` contre `reverse`, puis `orig` contre `shuffle`. Têtes `mean`, `halves`, `concat`, `attn_pos`.
- Les deux versions d'un clip vont dans le même batch, donc toujours du même côté du split.
- `orig` contre `shuffle` est facile, car la continuité entre frames suffit. Le résultat informatif est `orig` contre `reverse`.
- Donner l'accuracy globale et par groupe G1 à G4.
- **Accepté si**, sur données factices, `mean` donne exactement 0,5 pour `dinov3` (les deux versions ont la même moyenne, donc une seule des deux est correcte), et si `halves` et `attn_pos` dépassent 0,95. Pour `vjepa`, `mean` dépasse 0,85.
- Sur les vraies données, un `mean` par image différent de 0,5 signale un bug, à l'arrondi numérique près.
- Commit : `feat: extension 2, classifieur d'ordre`

### Étape 10 : position spatiale, grilles 2x2
- Hypothèse testée : l'écart vient du pooling spatial. ViT-B seulement.
- `grids.py` réduit chaque fichier par blocs de 64 clips, sans le charger en entier (jusqu'à 11 Go), avec `g.reshape(n, T, 2, 8, 2, 8, D).mean(axis=(3, 5), dtype=np.float32)`, vers `cache/`. Le 1x1 est la moyenne du 2x2.
- Les 4 quadrants sont concaténés en `[B, T, 4D]` : les têtes et la boucle servent sans modification.
- Plan factoriel {1x1, 2x2} x {`mean`, `halves`} x {`dinov3`, `vjepa_img`, `vjepa`}. Croiser les deux facteurs est nécessaire : une moyenne temporelle de la grille 2x2 dit où est l'objet, pas dans quel sens il va.
- Entraînement sur `grid_train` (1 740 clips), LR et WD choisis par validation croisée à 5 plis dans `grid_train`, évaluation sur `grid_val`. **Ne jamais comparer ces chiffres à ceux du train complet.**
- Limite à afficher : 870 clips donnent une erreur-type allant jusqu'à 1,7 point sur le top-1, et G2 n'a que 30 clips (6 classes x 5), soit jusqu'à 9 points. Donner les écarts avec `paired_bootstrap`.
- **Accepté si** un test compare la réduction 2x2 à une boucle explicite sur les quadrants.
- Commit : `feat: sondes sur grilles 2x2`

### Étape 11 : tableaux et figures
`report.py` lit les `metrics.json` finaux et écrit des CSV et des figures, sans texte d'analyse (rédaction réservée aux étudiants) :
1. Baseline : top-1, G1 à G4, intra-paire G1 et G2, moyenne ± écart-type.
2. Permutations : écart à `orig` par variante, taux vers la partenaire.
3. Têtes : score, paramètres, et part de l'écart comblée = (DINOv3 avec tête − DINOv3 `mean`) / (V-JEPA `mean` − DINOv3 `mean`).
4. Classifieur d'ordre, global et par groupe.
5. Grilles : plan factoriel avec intervalles à 95 %.

Commit : `feat: tableaux et figures`

ViT-L : relancer les étapes 7 à 9 avec `--set size=vitl`, sans changer le code. À faire seulement si le temps et les crédits le permettent.

## Annexe A : proposition pour `configs/class_groups.yaml`

**À valider par Lylian et Fouad avant tout résultat sur la val.** Les libellés viennent de la liste officielle des 174 classes ; le choix des groupes est une proposition.

```yaml
G1:
  pairs:
    - ["Opening [something]", "Closing [something]"]
    - ["Moving [something] up", "Moving [something] down"]
    - ["Moving [something] closer to [something]", "Moving [something] away from [something]"]
    - ["Moving [something] and [something] closer to each other", "Moving [something] and [something] away from each other"]
    - ["Moving [something] towards the camera", "Moving [something] away from the camera"]
    - ["Approaching [something] with your camera", "Moving away from [something] with your camera"]
    - ["Turning the camera upwards while filming [something]", "Turning the camera downwards while filming [something]"]
    - ["Folding [something]", "Unfolding [something]"]
    - ["Covering [something] with [something]", "Uncovering [something]"]
    - ["Putting [something] into [something]", "Taking [something] out of [something]"]
    - ["Burying [something] in [something]", "Digging [something] out of [something]"]
G2:
  pairs:
    - ["Pushing [something] from left to right", "Pushing [something] from right to left"]
    - ["Pulling [something] from left to right", "Pulling [something] from right to left"]
    - ["Turning the camera left while filming [something]", "Turning the camera right while filming [something]"]
  reverse_partner:
    - ["Pushing [something] from left to right", "Pulling [something] from right to left"]
    - ["Pushing [something] from right to left", "Pulling [something] from left to right"]
    - ["Turning the camera left while filming [something]", "Turning the camera right while filming [something]"]
G3:
  classes:
    - "Poking [something] so lightly that it doesn't or almost doesn't move"
    - "Poking [something] so it slightly moves"
    - "Pretending to poke [something]"
    - "Pushing [something] so that it slightly moves"
    - "Touching (without moving) [part] of [something]"
    - "Squeezing [something]"
    - "Pretending to squeeze [something]"
    - "Twisting [something]"
    - "Pretending or trying and failing to twist [something]"
    - "Bending [something] so that it deforms"
    - "Trying to bend [something unbendable] so nothing happens"
    - "Tearing [something] just a little bit"
    - "Spinning [something] so it continues spinning"
    - "Spinning [something] that quickly stops spinning"
G4:
  classes:
    - "Holding [something]"
    - "Holding [something] behind [something]"
    - "Holding [something] in front of [something]"
    - "Holding [something] next to [something]"
    - "Holding [something] over [something]"
    - "Showing a photo of [something] to the camera"
    - "Showing [something] behind [something]"
    - "Showing [something] next to [something]"
    - "Showing [something] on top of [something]"
    - "Showing [something] to the camera"
    - "Showing that [something] is empty"
    - "Showing that [something] is inside [something]"
```

Les 120 autres classes comptent seulement dans le top-1 global.

## Annexe B : données factices

Même arborescence, mêmes noms de fichiers et mêmes CSV que la VM, en float16, D réduit (32 par défaut). `labels.json` contient des noms génériques tant que `configs/class_groups.yaml` n'existe pas (voir étape 3). Les tests utilisent une version plus petite (24 classes, dont 8 paires) écrite dans `tmp_path`.

Pour un clip de classe c, avec `ramp[t] = (t - 7.5) / 7.5` et `s = +1` ou `-1` selon le membre de la paire (0 hors paire) :

```
image[t]  = base[c] + s * ramp[t] * w[c] + 0.5 * ramp[t] * arrow + bruit
video[j]  = moyenne de image[2j], image[2j+1]  +  m * (s * v[c] + 0.5 * arrow_v)
```

- `base`, `w` et `v` sont communs aux deux membres d'une paire : seule la direction les distingue. Hors paire, ils sont propres à la classe.
- `m` vaut +1 pour `orig` et `stride`, −1 pour `reverse`, 0 pour `shuffle`. Pour ces variantes, `video` se calcule sur les frames déjà permutées.
- `arrow` et `arrow_v` sont communs à toutes les classes. Sans eux, l'inverse d'une classe est exactement sa partenaire et le classifieur d'ordre reste au hasard.
- `perm` = `np.random.default_rng(video_id).permutation(16)`, comme les vraies données.
- Grilles : 2 clips par classe en train et 1 en val, égales à `image` et `video` plus un décalage de moyenne nulle par quadrant.

Les seuils des étapes 6 et 9 ont été vérifiés sur un prototype de ce générateur (24 classes, D = 32, 40 clips par classe en train et 20 en val, bruit d'écart-type 1, 30 epochs, batch 128, LR 3e-3, WD 1e-2). Le classifieur d'ordre a été entraîné 15 epochs.

# Les trois dépôts de l'étude et la gestion des scores

L'étude d'intelligence collective en collaboration BIM repose sur trois dépôts. Deux produisent des
données, le troisième les analyse.

| Dépôt | Rôle | Ce qu'il produit |
| --- | --- | --- |
| [POGS_Fr](https://github.com/Lannuzel/POGS_Fr) | Batterie d'intelligence collective (fork de CCI-MIT/POGS), passée en navigateur par chaque triade | Scores par tâche, journal d'événements, états des tâches |
| [BIM_Project_VR](https://github.com/Lannuzel/BIM_Project_VR) | Application de réalité virtuelle multi-utilisateur (Unity, Meta Quest), trois scénarios BIM | Regard, visage, positions, audio, bilan de fin de tâche de chaque casque |
| **TRACE** (ce dépôt) | Pipeline d'analyse | Scores, indices non verbaux, statistiques, rapport |

```
POGS_Fr ──exports de session──▶ ingest_pogs.py ──▶ data/data_TCI/bimNNN/ ──▶ analyse_TCI/  ──▶ c-factor, RME, Riedl ─┐
                                                                                                                  ├─▶ rapport/v2
BIM_Project_VR ──fichiers des casques──▶ ingest_bim_vr.py ──▶ data/<T>/VR/<Sn>/bimNNN/<rôle>/                       │
                                                   ├──▶ run_inv.py ──────────────────▶ indices non verbaux (INV) ─┤
                                                   └──▶ evaluation_performance_scenario/ ─▶ Score_perf_tsk ───────┘
```

## L'identifiant de groupe relie tout

Une triade porte le même identifiant `bimNNN` dans les trois dépôts ; la seconde session d'un groupe
(T2) s'écrit `bimNNN_2`. C'est la seule clé de jointure entre les scores.

| Où | Comment l'identifiant est fixé |
| --- | --- |
| POGS_Fr | à l'ingestion : `python scripts/ingest_pogs.py --source <exports> --dest <data> --group bimNNN` (le suffixe de session POGS n'est pas imposé, c'est le nom du dossier qui fait foi) |
| BIM_Project_VR | à l'ingestion : `python scripts/ingest_bim_vr.py --source <sessions> --dest <data> --timepoint T1 --group bimNNN`, ou directement à la réception avec `docs/receive_data.py --layout trace --group bimNNN` |
| TRACE | nom du dossier de groupe ; les groupes écartés de toutes les analyses sont listés une seule fois dans `scripts/common/constants.py` (`EXCLUDED_GROUPS`) |

## Les quatre familles de scores

| Famille | Source | Calcul dans TRACE | Fichier lu par le rapport |
| --- | --- | --- | --- |
| Intelligence collective (c-factor, RME) | POGS_Fr, `TaskScore_*.csv` (`TotalScore` par tâche d'équipe) | `analyse_TCI/TCI.py` : première composante principale des scores de tâches standardisés | `results/TCI/c_scores*.csv` |
| Indicateurs d'équipe de Riedl (compétence, stratégie, effort, congruence) | POGS_Fr, `EventLog*.csv` et `TaskSnapshot_*` | `analyse_TCI/compute_team_indicators_rields.py` | `results/indices_collab/riedl_group_summary.csv` |
| Performance de tâche BIM (`Score_perf_tsk`) | BIM_Project_VR, bilans `*_ChairePositionData.csv` (S1), `*_ReservationPositionData.csv` (S2), `*_CalepinagePositionData.csv` (S3) ; exports Revit pour la modalité PC | `evaluation_performance_scenario/` puis `run_performance.py` | `results/performance_task/recap_scores_all.csv` |
| Indices non verbaux (INV) | BIM_Project_VR, regard, visage, positions, audio | `run_inv.py` | `results/INV/high_level_features.csv` |

Les questionnaires (TMS, cohésion) forment une cinquième source, saisie hors de ces dépôts et traitée par
`analyse_questionnaire/`.

### Scores POGS : qui calcule quoi

POGS calcule lui-même le score de chaque tâche (`CompletedTaskScore.totalScore`), soit par un script
`taskScore.js` du plugin, soit par son serveur Python de scoring (tâches de frappe). Les règles par tâche
sont décrites dans le README de POGS_Fr, section « Scoring des tâches ». TRACE ne recalcule pas ces
scores : il les agrège. Deux conséquences :

- un changement de règle de scoring dans POGS_Fr (par exemple le brainstorming, qui compte aujourd'hui les
  catégories trouvées et non les mots) change le c-factor ; il faut le dater et recalculer `TCI.py` sur
  toutes les sessions ;
- `TCI.py` lit les colonnes `StudyPrefix`, `SessionId`, `TaskName`, `SoloTask`, `TotalScore` sur la
  deuxième ligne du fichier, séparateur `;`. `ingest_pogs.py` vérifie cet en-tête à l'ingestion.

### Score de performance BIM : qui calcule quoi

L'application VR n'attribue aucun score. Elle écrit l'état final de la scène (le « bilan »), avec le
`MARKER` de début de tâche et le statut `Succeed` / `TimeOut`. TRACE compare ce bilan à une solution de
référence :

| Métrique | Définition | Poids |
| --- | --- | --- |
| M1, consignes | part des règles du scénario respectées | 0,5 |
| M2, nombre | F1 entre objets attendus et objets placés dans la tolérance | 0 |
| M3, précision | `100 × exp(−MAE / 0,8 m)` sur les objets appariés | 0,5 |
| M4, temps | `1 − durée / 1500 s`, durée comptée du `MARKER` au dernier relevé | 0 |

Les poids sont dans `scripts/common/constants.py` (`PERF_WEIGHTS`), les solutions de référence dans
`scripts/evaluation_performance_scenario/corrections/`. Le lecteur des bilans
(`scripts/common/unity_bilan.py`) accepte l'ancien format libre et le CSV `;` des versions récentes de
l'application.

## Changer de bâtiment (nouvelle maquette Revit)

Le score de performance dépend du bâtiment : la solution de référence est exprimée dans le repère de la
scène Unity. Une nouvelle maquette demande donc trois choses, dans l'ordre :

1. côté BIM_Project_VR, importer le `.fbx` exporté de Revit avec l'outil d'import de carte (voir le README
   de l'application, section « Nouvelle carte à partir d'un FBX Revit ») ; l'outil écrit un descripteur de
   carte (`map.json` : identifiant, échelle, origine) ;
2. établir la solution de référence de chaque scénario sur cette carte, dans le repère Unity, et la déposer
   dans `corrections/` sous un nom qui porte l'identifiant de carte ;
3. lancer les évaluateurs avec cette solution (`--solution`), l'identifiant de carte étant celui inscrit
   dans le manifeste `*_Session.json` de chaque casque.

Tant que l'étape 2 n'est pas faite, les enregistrements de la nouvelle carte restent exploitables pour les
indices non verbaux, mais pas pour `Score_perf_tsk`.

## Ordre d'exécution de bout en bout

```bash
# 1. Ranger les données
python scripts/ingest_pogs.py   --source exports_pogs/session_12 --dest data --group bim012
python scripts/ingest_bim_vr.py --source sessions_vr             --dest data --timepoint T1 --group bim012

# 2. Scores issus de POGS
python scripts/analyse_TCI/TCI.py data/data_TCI --out results/TCI/c_scores.csv --missing mean
python scripts/analyse_TCI/compute_team_indicators_rields.py --groups data/data_TCI \
       --c-scores results/TCI/c_scores.csv --out-dir results/indices_collab

# 3. Scores et indices issus de BIM_Project_VR
python scripts/run_inv.py --data-dir data --out-dir results/INV
python scripts/run_performance.py --results-dir results

# 4. Rapport
python scripts/rapport/v2/main.py --results-dir results --out-dir results/rapport_v2
```

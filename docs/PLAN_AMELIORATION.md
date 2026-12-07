# TRACE : analyse complète et plan d'amélioration

*Analyse du 9 novembre 2026, à partir du clone `C:\Dev\recette\TRACE` (dépôt
<https://github.com/Lannuzel/TRACE---Traceable-Reproducible-Analysis-of-Collective-Emergent-States>, `main` à
`e61d336`, 10 commits). Lecture seule : aucun script du dépôt n'a été exécuté ; seuls `git`, la lecture des
fichiers et `python -m py_compile` ont servi. Chaque point cite `fichier:ligne`. Les constats marqués CONFIRMÉ
sont certains à la lecture du code ; PLAUSIBLE signale un défaut probable à vérifier sur données.*

---

## 0. Résumé

- **Taille** : 94 fichiers Python, 67 800 lignes (dont `rapport/v2/main.py` seul : 7 088 ; `config/inv_features_config.py` : 3 318), 11 documents Markdown (3 161 lignes), 4 scripts PowerShell, 3 CSV et 1 xlsx de solutions, 2 graphes Dynamo. Aucun `requirements.txt`, aucune licence, aucun `CITATION.cff`, aucun test automatisé, aucune CI.
- **Compatibilité avec BIM_Project_VR** : **une incompatibilité bloquante** (le module visage exige une colonne `Timestamp`, l'application écrit maintenant `Time;NetTime;Utc;…`), **un écart de structure** (TRACE attend `<T1_x>/VR/<S1|S2>/<bimNNN>/<calculateur|modelisateur|lecteur>/`, le récepteur de l'application range par `<marqueur>_<session>/<Rôle>_<casque>/`), et une **absence totale de prise en charge de XP3** (calepinage) et du manifeste `*_Session.json`. Le détail et les corrections sont au § 2.
- **Bugs de calcul confirmés** qui faussent des résultats publiés ou publiables : une trentaine, dont un pourcentage de validité toujours négatif (`analyze_gaze.py:564`), un orchestrateur qui écrase ses propres sorties (`run_inv.py:230-244`), une règle de conformité S2 toujours vraie (`eval_consignes_s2.py:206`), un script PowerShell S2 VR syntaxiquement cassé, des familles FDR différentes entre la synthèse et les tableaux détaillés du rapport, des bootstraps non appariés en analyse de chemins, une sélection stepwise évaluée sur l'échantillon qui a servi à la sélectionner. Liste complète au § 3, P0.
- **Dette structurelle** : `rapport/v2/main.py` contient trois rapports entrelacés dans une fonction de 2 315 lignes ; neuf copies de l'affectation hongroise ; sept définitions divergentes de `EXCLUDED_GROUPS` ; cinq implémentations de l'alpha de Cronbach ; cinq parseurs différents de la ligne `MARKER` ; des chemins `D:\…` par défaut dans une quinzaine de scripts.
- **Documentation** : quatre arborescences du dépôt divergentes, des scripts cités qui n'existent plus, des formules M2/M3/M4 documentées différemment du code, des identifiants de groupes toujours présents malgré le commit « Remove dataset-specific identifiers ».

Le plan (§ 3) classe ~180 points en cinq niveaux : P0 critique, P1 majeur, P2 architecture, P3 hygiène, P4 nettoyage, P5 documentation, puis propose un séquencement en six lots (§ 4).

---

## 1. État des lieux

### 1.1 Ce que fait le dépôt

Pipeline d'analyse de triades (étude longitudinale CESI LINEACT, VR + PC) : extraction d'indices non verbaux
(parole, regard, visage), fusion en indices de haut niveau (HLF), analyse de structure (PCA), évaluation de la
performance des tâches S1/S2, c-factor et indicateurs de Riedl, questionnaires, rapport PDF, PLS-SEM / MLM,
sociogramme multimodal. L'application BIM_Project_VR produit les données VR brutes qu'il consomme.

### 1.2 Cartographie (lignes)

| Zone | Fichiers principaux | Lignes | Point d'entrée |
| --- | --- | --- | --- |
| Orchestration | `run_inv.py`, `run_performance.py`, `build_schema.py` | 868 | CLI |
| Commun | `common/{constants,io_utils,metadata,stats,temporal}.py` | 797 | importé |
| Configuration INV | `config/inv_features_config.py` | 3 318 | importé |
| Extraction INV | `analyse_inv/{speech,gaze,face,hlf}/`, `analyze_inv_structure.py` | ~13 000 | `run_inv.py` |
| Performance de tâche | `evaluation_performance_scenario/` (S1, S2, PC, VR, corrections, Dynamo) | ~6 000 | 4 `.ps1` + `score_groupes.py` |
| Statistiques perf | `analyse_performance/` | 1 500 | CLI (3 scripts sans entrée) |
| c-factor / Riedl | `analyse_TCI/` | 2 965 | CLI |
| Questionnaires | `analyse_questionnaire/` | ~2 400 | CLI + sous-processus du rapport |
| Rapport PDF | `rapport/v2/main.py` + 30 modules | ~27 000 | CLI |
| SEM / MLM | `sem/pls_sem_vr.py` | 2 255 | importé par le rapport |
| Sociogramme | `visualisation_sociale/` | 1 954 | CLI |

### 1.3 Méthode de cette analyse

Trois revues parallèles par zone (cœur INV ; statistiques et rapport ; scoring, documentation et hygiène) plus
une analyse croisée des formats d'entrée avec le code des enregistreurs de BIM_Project_VR (`Assets/Scripts/*Logger*.cs`,
`SessionClock.cs`, `SessionManifest.cs`, `docs/receive_data.py`). Les constats ont été recoupés par `grep` et
par compilation (`py_compile` : 94/94 fichiers passent, 4 `SyntaxWarning` d'échappement dans des docstrings).

---

## 2. Compatibilité avec les sorties de BIM_Project_VR

### 2.1 Ce que l'application produit aujourd'hui (branche `main`, 9 novembre 2026)

Sur chaque casque, dossier plat `Android/data/<app>/files/Data/`, fichiers préfixés `YYYY-MM-DD_HH-mm-ss_` :

| Fichier | En-tête / format | Marqueur et fin |
| --- | --- | --- |
| `*_EyeTrackingData.csv` | `Time;NetTime;Utc;RayOriginX;RayOriginY;RayOriginZ;HitPointX;HitPointY;HitPointZ;ObjectHit` ; `Time` et `NetTime` en culture invariante, **coordonnées en culture courante** (virgule possible) | `t;net;utc;MARKER` ; `END` final |
| `*_FaceTrackingData.csv` | `Time;NetTime;Utc;<70 noms OVRFaceExpressions>` ; poids `F4` en culture courante | idem |
| `*_UsersPositions.csv` | `Time;NetTime;Utc;Player0_PosX;…;<Autre>_PosX;…` à 2 Hz ; `N/A` si absent | idem |
| `*_Audio.wav` | PCM 16 bits mono 44,1 kHz, **démarre au chargement de la scène**, bip 1 kHz 0,5 s amplitude 0,8 inséré au marqueur ; coupures comblées par du silence | — |
| `*_ChairePositionData.csv` (XP1) | en-tête `Time; ID ; Position` puis lignes `t, nom, x, y, z` (séparateur **virgule**, `F3` culture courante) ; `Task Status , Succeed` | `t;MARKER` ; `END` |
| `*_ReservationPositionData.csv` (XP2) | idem avec tag, rotation, échelle | idem |
| `*_CalepinagePositionData.csv` (XP3) | `Time; nom; type; (x, y, z); taux` | idem |
| `*_FeedbackData.csv` | `Time;NetTime;Utc;Feedback;Event;Role;Target;Value;Count;Total;Ratio;Who` (si feedbacks actifs) | idem |
| `*_Session.json` | session, rôle, scène, casque, version, `markerLocalTime/NetTime/Utc`, `end*`, feedbacks, fichiers | — |

Le récepteur `docs/receive_data.py` range les envois dans `<out>/<markerUtc>_<session>/<Rôle>_<casque>/`.

### 2.2 Ce que TRACE attend (sources dans le code)

| Modalité | Dossier | Fichier | Colonnes | Séparateur | Origine du temps |
| --- | --- | --- | --- | --- | --- |
| Découverte | `<T1_x>/VR/<Sn>/<bimNNN>/` avec sous-dossiers **`calculateur`, `modelisateur`, `lecteur`** (`common/io_utils.py:172-197`, `metadata.py:19-49`) | — | — | — | — |
| Audio | `<grp>/<role>/` | `*.wav` le plus récent (`io_utils.py:160-165`) | — | — | bip = **maximum d'amplitude global** (`analyze_audio.py:77-93`), début `bip + 0,05 s` |
| Regard brut | `<grp>/<role>/` | `*_EyeTrackingData.csv` (`reconstruct_eyetracking.py:143-171`) | `Time`, `RayOrigin*`, `HitPoint*`, `ObjectHit` | `;`, décimale auto | ligne MARKER = **exactement 2 champs** `t;MARKER` (`reconstruct:91-93`) ; `analyze_gaze.py:111-127` prend le 1er champ de la 1re ligne contenant MARKER |
| Positions | même dossier | `*UsersPositions.csv` | `Timestamp` **ou** `Time` (`reconstruct:128`), `Player0_PosX/Y/Z` | `;` | premier échantillon |
| Visage | `<grp>/<role>/` | exactement un `*_FaceTrackingData.csv` (`analyze_aus_group.py:501-508`) | **`Timestamp` obligatoire** (`:54,521`), AU `CheekRaiserL/R`, `LipCornerPullerL/R`, `InnerBrowRaiserL/R`, `BrowLowererL/R`, `LipCornerDepressorL/R`, `ChinRaiserT/B` | `;` + `,` | 1re ligne MARKER (n'importe quelle colonne) |
| Performance S1 | `…\VR\S1\bimNNN\modelisateur\*_ChairePositionData.csv` (`run_perf_s1_vr.ps1:14-46`) | freeform `t, nom, (x, y, z)` **décimales point** (`performance_eval_unified.py:66-68`) | — | `;` puis sniff | dernier timestamp |
| Performance S2 | `…\VR\S2\bimNNN\**\modelisateur\**\*ReservationPositionData*.csv` | freeform `t,nom, x, y, z[, rot×4, scale×3]` **décimales virgule obligatoires** (`S2/VR/performance_eval.py:126,141`) | — | auto | dernier timestamp |
| Sociogramme | `<grp>/<role>/` | regard : `Time`, `HitPoint*`, `ObjectHit` (`mirage_sociogram.py:471`) ; positions : **`Timestamp`**, `Player0_*` (`:500`) ; visage : `Timestamp` | `;` + `,` strict | regard/positions : premier échantillon ; visage : MARKER ; audio : bip |

### 2.3 Incompatibilités et risques

| # | Gravité | Constat | Où corriger |
| --- | --- | --- | --- |
| C1 | **Bloquant** | Visage : `preprocess_time_align(time_col="Timestamp")` lève `ValueError` sur l'en-tête actuel `Time;NetTime;Utc;…` (`analyze_aus_group.py:54-65,521`, `mirage_sociogram.py:542`). Avant la recette l'en-tête était `Timestamp` (`FaceExpressionRecorder.cs` à l'étiquette `v3.0-avant-recette`). | TRACE : accepter `Time` comme `Timestamp` (un seul lecteur commun, cf. P0-INV-6). |
| C2 | **Bloquant** | Sociogramme : positions exigent littéralement `Timestamp` (`mirage_sociogram.py:500`) ; même renommage. | TRACE, même correction. |
| C3 | **Bloquant** | Structure de dossiers : rôles attendus en minuscules sans suffixe, timepoint et scénario lus dans les noms de dossiers ; le récepteur produit `<Rôle>_<casque>` et aucun `VR/S1/T1_x`. Le manifeste `*_Session.json` (rôle, scène, marqueur, fichiers) n'est lu par aucun script. | Écrire `scripts/ingest_bim_vr.py` : lit chaque `*_Session.json`, déduit rôle → dossier minuscule, scène → `S1` (Exp1), `S2` (Exp2), `S3` (Exp3), timepoint et groupe passés en argument ou lus d'une table, copie/relie les fichiers dans l'arborescence TRACE et vérifie la présence des 4 fichiers par rôle. Côté application : option `--layout trace` dans `docs/receive_data.py`. |
| C4 | Majeur | XP3 (calepinage) : aucun évaluateur, aucune solution de référence, `S3` inconnu des scripts PowerShell (`^bim…` + `S1|S2` dans `score_groupes.py:222-231`). | TRACE : évaluateur `S3/VR` sur `*_CalepinagePositionData.csv` (nom, type, position, taux de brassage) + `corrections/VR_S3.csv` à produire avec l'équipe ; `score_groupes` généralisé à `S\d+`. |
| C5 | Majeur | Parseurs de performance incohérents avec la culture du casque : S1 exige des décimales **point** entre parenthèses, S2 des décimales **virgule** ; l'application écrit les coordonnées avec la culture courante du casque (`ChairPositionDataLogger.cs:104`, `ReservationPositionDataLogger.cs:96`) : un casque en français donne des virgules, en anglais des points. Un format inattendu donne une exception (S1) ou **0 placement silencieux** (S2). | Application : écrire tous les nombres en `CultureInfo.InvariantCulture` et un vrai CSV `;` à colonnes nommées (`Time;Name;Tag;X;Y;Z;…`). TRACE : un seul parseur tolérant `[.,]` dans `common/`, échec explicite si aucune ligne parsée. |
| C6 | Majeur | Audio : détection du bip par maximum global ; l'audio démarre désormais au chargement de la scène (plusieurs minutes de lobby avant le bip) : un choc micro ou un cri avant le marqueur désaligne la piste de plusieurs secondes, sans contrôle. | TRACE : détecteur à filtre passe-bande 1 kHz / durée 0,5 s (le `viewer.py:154-220` en a déjà un), garde-fou « écart entre bips des trois rôles < 60 s », repli sur `markerLocalTime` du manifeste. |
| C7 | Majeur | Origines temporelles : le sociogramme cale le regard et les positions sur le **premier échantillon** et non sur le MARKER (`mirage_sociogram.py:456`) ; comme les CSV démarrent au chargement de la scène, ces couches sont décalées de toute la durée du lobby par rapport à la parole et au visage. | TRACE : caler les quatre couches sur le MARKER (ou sur `NetTime`, voir C10). |
| C8 | Mineur | MARKER à 4 champs (`t;net;utc;MARKER`) : `reconstruct_eyetracking.py:91-93` n'isole que les lignes à 2 champs, la ligne entre donc dans les données (devient NaN, éliminée ensuite) ; `analyze_gaze.py` et le visage la détectent correctement. Résultat correct mais fragile. | TRACE : parseur MARKER unique (« dernier champ == MARKER »). |
| C9 | Mineur | Colonnes supplémentaires `NetTime` (numérique) et `Utc` (texte) : coercées en NaN puis interpolées (`analyze_aus_group.py:85-88`) ; `ObjectHit` déjà détruit par la coercition de `reconstruct_eyetracking.py:105-109` (bug indépendant). Sans effet sur les AU nommées, mais polluent les sorties. | TRACE : exclure les colonnes de temps et de texte de la coercition. |
| C10 | Opportunité | `NetTime` (horloge Photon identique sur les trois casques) et `markerNetTime` du manifeste permettent un alignement inter-casques direct, sans bip ni hypothèse de simultanéité du MARKER par rôle (`analyze_aus_group.py:69-78` recale chaque rôle sur son propre MARKER). | TRACE : si `NetTime` présent, l'utiliser comme axe commun ; sinon repli actuel. |
| C11 | Opportunité | `*_FeedbackData.csv` (condition expérimentale, événements de feedback) et les champs `feedbackGaze/Voice/Face` du manifeste ne sont pas exploités. | TRACE : colonne `feedback_condition` dans les clés d'analyse ; ingestion des événements comme covariable. |
| C12 | Mineur | Positions : la colonne du second joueur est nommée d'après le `userName` de la scène (`Lecteur` en XP1/XP2, `Modelisateur` en XP3), `Player0` est le porteur du casque : conforme à l'hypothèse de TRACE, mais à documenter dans les deux dépôts. | Documentation. |
| C13 | Mineur | Unité du temps : `Time` = `Time.time` Unity (s), fréquence regard ≈ 35 Hz, positions 2 Hz, visage au framerate : conforme aux hypothèses de TRACE (`analyze_gaze.py:652` grille 20 Hz). | Rien. |

**À corriger à terme côté BIM_Project_VR** (à ajouter au cahier des charges de la prochaine vague) :
1. tous les nombres en `CultureInfo.InvariantCulture` dans les six enregistreurs (aujourd'hui seuls `Time` et `NetTime` le sont) ;
2. bilans XP1/XP2/XP3 en vrai CSV `;` à colonnes nommées, sans la ligne `Task Status , …` hors format ;
3. option `--layout trace` du récepteur, ou script d'export commun, pour produire l'arborescence attendue ;
4. ligne MARKER identique dans tous les fichiers (déjà le cas sauf les trois bilans, qui écrivent `t;MARKER` sans `NetTime;Utc`).

---

## 3. Plan d'amélioration priorisé

### P0 — Critique : résultats faux ou chaîne cassée (à corriger avant toute nouvelle analyse)

**Compatibilité BIM (voir § 2)** : C1, C2, C3.

**Cœur INV**
- `analyze_inv/gaze/analyze_gaze.py:564` — CONFIRMÉ — `~np.any(...).sum()` : la négation s'applique après la somme, `pct_dir_valid` est toujours négatif dans `metrics_participants.csv`. Écrire `(~np.any(...)).sum()`.
- `run_inv.py:230-244` — CONFIRMÉ — `analyze_inv_structure.py` lancé deux fois avec le même `--out` : le second passage (`vr-only`) écrase `with_pruning/` et `without_pruning/` du premier ; `FROZEN_INV_SUBDIR` (`inv_features_config.py:2936`) n'est jamais produit. Passer un `--out` distinct.
- `run_inv.py:172` — CONFIRMÉ — `corrected_dir = out_dir/../../eyetracking_corrected` remonte deux niveaux au lieu d'un : le regard ne trouve aucune session, sortie vide sans erreur.
- `run_inv.py:74-77,164-184,200-216` — CONFIRMÉ — codes retour des sous-scripts ignorés (WARN) : HLF et PCA tournent sur des CSV périmés, `run_inv` sort en 0. Propager l'échec.
- `analyze_gaze.py:288-289` — CONFIRMÉ — dénominateur de `gaze_convergence_ratio` = frames valides du premier rôle seulement ; ratio biaisé, peut dépasser 1.
- `analyze_gaze.py:346-347` — CONFIRMÉ — `valid = ~(isnan(a12) & isnan(a21))` au lieu de `|` : `mutual_gaze_ratio` sous-estimé.
- `hlf/compute_high_level_features.py:810-831,911-916` — CONFIRMÉ — `participation_entropy` cité mais seule `audio_participation_entropy` existe : le terme (−0,25) de `tms_specialization_idx` est silencieusement omis.
- `hlf/compute_high_level_features.py:879,906,918` — CONFIRMÉ — `np.sum` propage NaN : `tms_credibility_idx` et `tms_coordination_idx` sont NaN pour tous les groupes PC dès qu'un CSV regard est chargé.
- `hlf/compute_high_level_features.py:273-277` — CONFIRMÉ — `gaze_convergence_episode_dur_mean_s` = durée **totale** (nom trompeur reconnu dans la config, jamais corrigé).

**Performance de tâche**
- `evaluation_performance_scenario/S2/VR/run_perf_s2_VR.ps1:113` — CONFIRMÉ — backtick de continuation suivi de `} catch {` : le script ne se parse pas.
- `S2/VR/eval_consignes_s2.py:206,223-226` (et PC) — CONFIRMÉ — `\b(MUR|SOL)\b` ne matche jamais `CYLINDERMURV2` ni `…WALLV2` : hôte `UNK` des deux côtés, règle R3 toujours vraie (1/5 de M1 offert).
- `score_groupes.py:77-87` vs `eval_consignes_s2.py:465-483,503` — CONFIRMÉ — M1 S2 agrégé sur 6 booléens globaux (dont « 16/16 présents ») au lieu des 80 contraintes atomiques ; non comparable à M1 S1.
- `score_groupes.py:184-198` + `S1/performance_eval_unified.py:388-392` — CONFIRMÉ — `n_matched` = taille de l'affectation hongroise quelle que soit la distance, `within_tolerance` jamais utilisé : M2 ne dépend que des effectifs, M3 inclut des appariements aberrants, contredit la documentation.
- `S2/VR/performance_eval.py:308-315` vs `eval_consignes_s2.py:381-385` — CONFIRMÉ — appariement 2D (x,z) d'un côté, 3D de l'autre ; les objets superposés en hauteur des solutions (`VR_S2.csv:10-11`, `PC_s2.csv:14-15`) sont confondus.
- `S1/*/eval_consignes_align.py` (`auto_calibrate` + `rule_R7`) — CONFIRMÉ — R7 trivialement vraie après calibration.
- `score_groupes.py` — CONFIRMÉ — n'applique pas `EXCLUDED_GROUPS` alors que trois README l'affirment.

**Rapport et statistiques**
- `rapport/v2/main.py:1752` — CONFIRMÉ — `_read_csv` n'existe pas dans `main.py` : `NameError` avalé, le cache bayésien n'est jamais relu.
- `main.py:3066` vs `:3347` — CONFIRMÉ — familles FDR différentes entre la synthèse 3.1.9 et les blocs 3.2-3.5 (`CORE_*_V2` vs `CORE_*_REPORT`) : les `p_fdr` affichés ne concordent pas, contrairement au commentaire qui prétend l'avoir réglé.
- `py/behavioral_indices_build.py:13-15` (+ `_v2_common.py:40`, `build_report_cfactor_comparison.py:47`, `familiarity_vr_analysis.py:53`) — CONFIRMÉ — entrées lues depuis `<repo>/results` codé en dur : avec `--results-dir` différent, les rapports d'indices portent sur un autre jeu de données que le rapport principal.
- `py/pca_regression.py:276` — CONFIRMÉ — lit des sorties d'autres modes sous `results_dir` : le mode `pca_vr` dépend de l'ordre d'exécution.
- `py/pca_inv.py:264-300` — CONFIRMÉ — scores PC recalculés (scaler, imputation, périmètre différents) au lieu de lire `inv_dimensions.csv` : deux jeux de scores incohérents dans la section 5.
- `py/regression.py:834-900` — CONFIRMÉ — stepwise sur n≈12 jusqu'à 4 prédicteurs (ddl résiduels = 3), modèle choisi sur R² max, « validation croisée » calculée après sélection sur tout l'échantillon (fuite), folds de 2-3 observations.
- `py/network.py:24-34` — CONFIRMÉ — `classify_variable` par sous-chaînes dans le mauvais ordre : `audio_avg_speaking_turn_duration_s` classé « questionnaire » ; section 4.2 fausse.
- `py/questionnaire.py:985-991,1183-1217` — CONFIRMÉ — l'exclusion « ICC2k < 0,50 » promise par le README n'existe pas (stubs vides).
- `py/theory_diagrams.py:432-492` — CONFIRMÉ — « soutien empirique » sur `p` brut, paire de |ρ| max par couple de construits, `descriptive_only` ignoré.
- `sem/pls_sem_vr.py:1375,568-573,1502` — CONFIRMÉ — bootstraps à graines distinctes par chemin et `dropna` séparés : produits d'effets indirects non appariés, IC invalides ; `:1430,1499-1505` part « directe » = β bivarié, double comptage ; `:1700` `seed=hash(dim)` non reproductible.
- `analyse_TCI/compute_team_indicators_rields.py:145-150,1903-1909` — CONFIRMÉ — `normalize_group_id` réduit `bim065_2` à `bim065` : c'est le groupe à **garder** qui est exclu.
- `analyse_performance/multiple_regression_perf.py:27,31,59` — CONFIRMÉ — `EXCLUDED_GROUPS` inversé par rapport à `common/constants.py` ; exige une colonne `Perf_Z` qu'aucun producteur n'écrit : script inutilisable.
- `analyse_questionnaire/py/scenario_modalite.py:63-64` — CONFIRMÉ — `Participant` = index positionnel (colonne déjà renommée par `io_read.py`).
- `analyse_questionnaire/py/role_tests.py:22-26,57-67`, `plots.py:89-105` — CONFIRMÉ — tests inter-rôles sur réponses item-level poolées (pseudo-réplication).
- `analyse_questionnaire/main.py:112-125` — CONFIRMÉ — alpha « optimisé » pris sur une trace greedy, incohérent avec `cronbach_alpha_pruned.csv`.
- `py/behavioral_indices_v2_build.py:122-162`, `_v2_report.py:233-237,329,362` — CONFIRMÉ — verdicts H1/H2/H3, effectifs (« n=8 », « 12 groupes ») écrits en dur, indépendants des calculs ; `_v2_signs.py:117-155` grid search de signes évaluée sur l'échantillon qui sert de preuve.
- `py/cfactor_population_report.py:582-591`, `complementary_blocks.py:192,661,761` — CONFIRMÉ — dédoublonnage perf **avant** le filtre VR : score PC possible pour un profil VR.
- `visualisation_sociale/mirage_sociogram.py:487` — CONFIRMÉ — `astype(str).fillna("")` : les `ObjectHit` NaN deviennent `"nan"`, comptés comme objet partagé (JVA) et comme focus tâche.

### P1 — Majeur : biais, fragilité, reproductibilité

**Entrées et alignement**
- Cinq parseurs de MARKER différents (`analyze_gaze.py:111-127`, `reconstruct:91-93`, `refine_yaw:107`, `analyze_aus_group.py:45-51`, `analyze_gaze_old.py:49-60`) et trois lecteurs eye/positions (`diagnose`, `reconstruct`, `refine_yaw`) → `common/io_utils.parse_unity_csv()` unique : en-tête, séparateur, décimale, `Time|Timestamp`, MARKER (dernier champ), `END`, colonnes texte préservées, `NetTime` optionnel.
- `reconstruct_eyetracking.py:105-109` — `ObjectHit`/`PlayerLooked` coercés en NaN puis réécrits NaN dans le CSV corrigé alors que le résumé annonce « conservé ».
- `reconstruct_eyetracking.py:247,268,378,658` — colonnes requises accédées hors `try` : une session incomplète arrête tout le lot.
- `analyze_gaze.py:478-481` — repli sur l'union des plages si `t1 <= t0` : analyse de la phase pré-MARKER.
- `analyze_audio.py:77-93,494` — bip = argmax global sans contrôle (voir C6) ; `:152-155` vs `111-148` deux VAD différents (synchronie vs segments) ; `:601-611` ratios `inf` et chaîne `"inf"` dans le CSV.
- `analyze_aus_group.py:85-88` — interpolation positionnelle avec extrapolation aux bords : trous de capture remplis par des valeurs inventées ; `method="index"`, `limit_area="inside"`.
- `refine_yaw_eyetracking.py:88-100` — détection de décimale cassée ; `:355,372` `np.interp` sans tri ni `dropna` ; `:834` réécriture en place, non idempotente.
- Performance : `S1/performance_eval_unified.py:270-274` chemin « structuré » prend toutes les lignes (pas de filtre dernier timestamp) ; `:277-278` vs `S2:320-323` groupe vide = exception d'un côté, 0 silencieux de l'autre ; `S2/PC/eval_consignes_s2.py:143-144,167` épaisseur comparée sur le diamètre pour les murs ; échelle PC/VR (`PC_s1.csv` vs `VR_S1.xlsx`) : rapport réel ≈ 30, pas 25,7 ; M4 = 0 si durée inconnue (`score_groupes.py:203-207`) ; regex `^bim\d{3}$` côté PC exclut les `_2` ; `S2/VR/performance_eval.py:211-216` durée = dernier timestamp depuis le démarrage de l'application, pas depuis le MARKER.

**Statistiques**
- Politique FDR incohérente (par tableau, par VD, par VD×bloc, aucune) selon les modules ; aide `--fdr` fausse (`main.py:6729`) → une règle documentée.
- `main.py:2059` vs `:2065` critère ICC différent (0,10 bayésien / 0,30 ANOVA) ; `:4255-4264` note « p_fdr ≤ 0,05 » mais filtre `max_p=0,2` ; `:3272,3430,4566` vs `:3090,3366` `if inv_pruned_features:` vs `is not None`.
- `main.py:4949,5073` pipeline PCA exécuté deux fois, sorties dans le répertoire d'entrée ; `:2499,2510-2530` le rapport écrit dans `results_dir` (`sem/`, `merged_dataset/`, `_tmp_questionnaire_scope/`).
- `py/corr.py:147-168` vs `main.py:2623-2648` deux IC bootstrap Spearman (B, graine, backend pingouin/scipy) dans le même PDF ; `main.py:2612-2620` backend selon l'environnement.
- `py/regression.py:738` Breusch-Pagan non calculable ⇒ « OK » ; `py/h2b.py:614,631` ANCOVA 4 paramètres dès n=6 ; `_v2_silent.py:70-84`, `_v2_tms.py`, `_v2_tas.py` : dizaines de tests sans correction ; `behavioral_indices_analyze.py:620` NaN → « bas ».
- `py/pca_regression.py:90-104,109-170` familles PC figées d'une solution PCA particulière, encore exportées.
- `sem/pls_sem_vr.py:449` composite `nansum` sans renormalisation ; `:1667,1677` merge sur `group_id` seul (doublons T1/T2) ; `:1848-1861` standardisation MLM différente de 3.1.3.
- `analyse_TCI/TCI.py:172-173` signe PCA arbitraire repris par `compute_cfactor_population.py:521-527` ; `:339-341` imputation avant filtre de périmètre ; `:358` groupes sans RME retirés après avoir servi à la PCA ; `:88-90` `Path().glob` sur motif absolu → `NotImplementedError`.
- `compute_team_indicators_rields.py:1183-1189` congruence Pearson à 2 membres (±1 par construction) ; `:550-556` tri lexicographique de timestamps.
- `analyse_questionnaire/py/reliability.py:25-29` alpha via `nansum` (NaN → 0) ; `scenario_modalite.py:66-70,127-131` `groupby` qui perd toutes les lignes si une métadonnée manque.
- `py/data.py:455` filtre `notna` après `astype(str)` inopérant ; `:283,344,1132,1159` pertes de lignes silencieuses.

**Reproductibilité et exécution**
- Chemins `D:\…` par défaut : `analyze_gaze.py:636-645`, `reconstruct:598,601`, `refine_yaw:755-761`, `diagnose:765,768`, `analyze_inv_structure.py:2330,2373`, `main.py:2423`, `analyze_performance_effects.py:52-65,876`, `mirage_sociogram.py:1613`, `run_all_vr_mirage_sociograms.py:52`, les quatre `.ps1`, `cfactor_population_report.py:754` (`C:\Program Files\R\R-4.4.1\…`), `compute_lecteur_durations.py:96`, `adapter_revit_to_pc.py:215-221` (réécrit les données brutes **en place**). Rendre les arguments obligatoires, aucune écriture dans les données brutes.
- `EXCLUDED_GROUPS` défini sept fois avec des contenus divergents (`common/constants.py:19`, `v2/py/data.py:69`, `behavioral_indices_build.py:18`, `build_report_cfactor_comparison.py:52`, `familiarity_vr_analysis.py:59`, `analyze_performance_effects.py:108`, `multiple_regression_perf.py:27`) ; `--exclude-groups` non propagé à trois modes.
- Graines dispersées (42, 12345, 20260424, md5, `hash()`, non seedé) ; `warnings.filterwarnings("ignore")` global à l'import dans quatre modules ; backend matplotlib non fixé avant `pyplot` ; `.mplconfig` créé à la racine par dix modules.
- Polices reportlab : aucun `registerFont`, caractères hors WinAnsi (`≥`, `ρ`, `β`, `→`, `✓`, emoji) → glyphes manquants dans les PDF ; `Paragraph` sans échappement XML (noms de features contenant `&` ou `<`).
- Encodage console : `print` avec accents/emoji sous cp1252 Windows (`diagnose_eyetracking.py:528,555`, `analyze_aus_group.py:773`, …) malgré la règle annoncée dans le CHANGELOG.

### P2 — Architecture

- `rapport/v2/main.py` (7 088 l.) : `build_report` 2 315 l. avec trois sorties anticipées (trois rapports entrelacés), ~1 300 l. de sections métier (Riedl/TCI, familiarité, path analysis, MLM, synthèse) dans l'orchestrateur, `build_principal_sections_2_4_report` (589 l.) recopiant ~400 l. de `build_report`, `main()` 362 l. → découper en `py/sem_sections.py`, `py/riedl_tci_sections.py`, `py/inv_sections.py`, `py/questionnaire_scope.py`, un `build_report` par scope autour d'un `load_and_filter()` commun.
- Fonctions > 150 l. (par AST) : 25 dans le rapport (`pca_inv.render_inv_pca_section` 827, `regression.render_inv_stepwise_regression_section` 467, `pls_sem_vr` 267/339/482…), 6 dans l'INV (`process_group` 210, `run_one_group` 200, `process_one_group` 250, `analyze_inv_structure.main` 227…).
- Duplications à mutualiser dans `common/` : affectation hongroise et plus proche voisin (9 copies dans `evaluation_performance_scenario/`), alpha de Cronbach (5), z-score (6), Spearman « safe » (5), lecteur CSV (4 variantes + 9 couples essayés par `data.read_csv_auto`), filtre micro-épisodes (3 copies dans `analyze_gaze.py`), « familiarité VR » (4 implémentations), helpers de rendu `_sig_stars/_format_pvalue/_df_to_md/_df_to_pdf_table` (`pca_regression` ≡ `regression`/`corr`), indices v1/v2 (`_v2_report.py:55-216` ≡ `report.py:55-393`).
- Évaluateurs de performance : quatre scripts quasi identiques par paire (S1 PC/VR diff ≈ 40 l. sur 400 ; S2 PC/VR 55 % communs) → un évaluateur par scénario avec un module de « readers » par source (Revit, Unity), options `--sep`, `--calib`.
- Packaging : `scripts/analyse_inv/*` sans `__init__.py`, `sys.path.insert` différents dans 12 modules, monkeypatch global de `hashlib.md5` dans trois fichiers, import de `sem.pls_sem_vr` avant l'insertion du chemin (`main.py:218-223`, fonctionne par effet de bord) → paquet `trace/` installable (`pip install -e .`) et un seul bootstrap.
- Couplages temporels entre modes du rapport (le `bundle` ne couvre pas trois modes ; `pca_vr_regression` lit `stepwise_retained_features.json` produit par `inv_vr`) → contexte explicite passé en argument, plus de lecture de sorties d'un autre mode.
- Seuils statistiques dispersés (N_MIN_SIG, seuils réseau, ICC, Koo-Li, VIF codé quatre fois alors que `VIF_THRESHOLD_*` existe…) → `config/report_stats_config.py` ; constantes de traitement du signal (VAD, bip, fenêtres) → `config/signal_config.py`.
- `run_inv.py` : lance `analyze_gaze` sans ses prérequis (`diagnose`, `reconstruct`, `refine_yaw`), lance les étapes en `subprocess` sans `cwd` contrôlé, `--hlf-only` ignore `--speech-csv` si le fichier par défaut existe (`:202-206`) → orchestrateur unique qui enchaîne diagnose → reconstruct → refine → gaze, avec validation d'entrée (`validate_session()`) avant toute étape.
- `logging` configuré par le point d'entrée et utilisé partout (aujourd'hui `print` : 154 dans `analyze_inv_structure.py`, 83 dans `main.py`…) ; `except Exception: print` ciblés (`analyze_gaze:674`, `analyze_aus_group:794`, `reconstruct:693`, 12 dans `main.py`, 16 dans `pca_inv.py`, `compute_team_indicators_rields.py:1917`).

### P3 — Hygiène du dépôt et reproductibilité

- `pyproject.toml` (ou `requirements.txt` épinglé) : numpy, pandas ≥ 2, scipy, scikit-learn, statsmodels, matplotlib, librosa, openpyxl, reportlab, **tabulate, pingouin, networkx, pymc/arviz, markdown, Pillow** (utilisés, non déclarés) ; outils externes à documenter : OpenFace 2.x, ffprobe, Rscript.
- `LICENSE` (le README se dit « open ») et `CITATION.cff` (le README donne une référence à citer).
- `tests/` pytest : parseur CSV Unity (fixtures issues de BIM_Project_VR, culture point et virgule), MARKER/END, `aggregate_ipus_to_ca_turns`, détection de bip, `convergence_metrics`, `mutual_gaze_directional` (les trois bugs P0 auraient été détectés), fusion HLF, `exclude_invalid_groups`, `bh_fdr`, `normalize_group`, `merge_on_unit`, alpha, ICC, `score_simple_plus`, parseurs freeform S1/S2. Les deux « tests » actuels (`speech/test_turn_aggregation.py`, `rapport/v2/test_fdr_coherence_319.py`, ce dernier tautologique) ne sont pas collectés par pytest.
- CI GitHub Actions : `py_compile`, `ruff`, pytest, exécution de `run_inv.py` sur un jeu synthétique de trois rôles × 60 s.
- `.gitattributes` (`* text=auto eol=lf`, `*.ps1 eol=crlf`) et normalisation : CRLF sur 100 % des fichiers, mélange CRLF/LF dans les `.ps1` et `score_groupes.py`, BOM dans `PC_s1.csv`.
- `.gitignore` : ajouter `~$*.xlsx`, `.pytest_cache/`, `.ruff_cache/`, `*.log`.
- Point d'entrée unique multiplateforme pour la performance (`run_perf_eval.py` orchestrant évaluateurs + agrégation) à la place des quatre `.ps1` Windows à chemins `D:\`.
- `corrections/VR_S1.xlsx` → `VR_S1.csv` : le binaire contient le chemin SharePoint personnel et l'auteur (`xl/workbook.xml`, `docProps/core.xml`) ; retirer la colonne `Duration(s)` vide et le BOM de `PC_s1.csv`.
- Identifiants de groupes encore publiés malgré b153e25 : `PROJECT_DOCUMENTATION.md` (~40), `PROJECT_CONTEXT.md:10,195-196,359`, `evaluation_performance_scenario/README.md:163-166`, `MIRAGE_SOCIOGRAM_NOTES.md:81`, `rapport/v2/CHANGELOG.md:27`, `common/constants.py:19`, `adapter_revit_to_pc.py:48-54`, `TCI.py:41-46`, `pls_sem_vr.py:215-216,1649,2232`, `h2b.py:6-7,923` → externaliser dans un fichier de configuration non versionné (ou documenter que ce sont des pseudonymes publiables).
- Identité git : neuf commits sur dix avec une adresse personnelle `hotmail.fr` ; fixer `user.email`.
- Nommage : français/anglais mélangés (`utilitaires`, `rapport`, `corrections` vs `common`, `config`, `sem`), `rields` pour Riedl, `PC_s1.csv` vs `VR_S1.xlsx`, `run_perf_s1_vr.ps1` vs `run_perf_s2_VR.ps1`, `export.S1.dyn`, `ChairePositionData`.

### P4 — Nettoyage : fichiers et code à supprimer (l'historique git les conserve)

Fichiers entiers :
- `analyse_inv/gaze/analyze_gaze_old.py` (821 l.), `analyze_gaze_directional_old.py` (697 l., copie de `analyze_gaze.py`) ;
- `analyse_inv/generate_comparison_report.py` (compare des colonnes `*_old` que plus rien ne produit : rapport entièrement « col absente ») ;
- `evaluation_performance_scenario/score_v2.py` (0 octet), `S1/_legacy/performance_eval_PC.py`, `performance_eval_VR.py` ;
- `rapport/v2/py/longitudinal.py` (700 l., orphelin, et `n_pairs` toujours 0), `build_report_cfactor_comparison.py` (1 653 l., orphelin), `complementary_blocks/familiarity_vr_analysis.py` (patch ponctuel), `test_fdr_coherence_319.py` (tautologique, à remplacer par un vrai test) ;
- `analyse_performance/correlation_metrics_final.py`, `cronbach_alpha_performance.py`, `multiple_regression_perf.py` (sans point d'entrée, le dernier cassé) : supprimer ou brancher ;
- `build_schema.py` (figure statique exécutée à l'import, écrit dans le cwd) : déplacer hors du pipeline ;
- `utilitaires/build_inv_variable_inventory.py` dépend de `ci_multimodal_features_dimensions.csv` supprimé en 32d74bb (renvoie toujours `{}`) ; `compute_lecteur_durations.py` et `adapter_revit_to_pc.py` sont des outils ponctuels à documenter ou retirer.

Code mort dans des fichiers conservés :
- `main.py:952 render_pls_sem_vr_section` (146 l.) et `pls_sem_vr.run_pls_sem_vr` (`:1088-1226`), `:2406`, `:2560`, `:2936`, `:2957`, blocs `:5217-5226` et `:5528-5563` rendus morts par `retained_inv_cols = []` (`:5216`), 19 imports inutilisés ;
- `regression.py:88,318,386,508,601` (≈400 l.), `pca_regression.py:562`, `data.py:706,712`, `plots.py` (5 fonctions), `questionnaire.py` (9 fonctions) ;
- `analyze_gaze.py:377-415 stable_dir_episodes` + option `--stable-dir-min-s` sans effet ; `:700-801` fonctions placées après `if __name__ == "__main__"` (à déplacer dans `gaze/shared_object.py`, utilisées par le sociogramme) ; `refine_yaw:126-141 kabsch_yaw` ; `reconstruct` paramètre `markers` transmis jamais lu ; `common/temporal.py:69-82,145-178`, `io_utils.py:69-79,145-157,200-225` ;
- `compute_audio_features.py:67,142-156,177-243` (colonnes `int_*`, `_old`, `interrupt_*` jamais produites, z-score dupliqué) ; `compute_high_level_features.py:444-448,609-611,753-754,793-798,845-853,869-872,938-945,958-962` (compat ancienne analyse objet jamais alimentée) ; `analyze_aus_group.py:232,335,367-384 success` toujours 1 et option `--min_success` ;
- `eval_consignes_align.py` : `pairwise_dists`, `greedy_match`, `hungarian_match`, `estimate_transform`, option `--allow_scale` ; `score_groupes.py:96-98` branche CSV `rule/ok` ; `merge_csv_by_suffix.py:277 --min-files` ;
- imports inutilisés listés par AST dans ~25 fichiers (`math`, `re`, `scipy.signal`, `bh_fdr`, `Any`, `json`…) ; `SyntaxWarning` d'échappement dans `S2/VR/performance_eval.py:3,129`, `S2/*/eval_consignes_s2.py:4` (`r"""`).

### P5 — Documentation

- Une seule arborescence du dépôt (aujourd'hui quatre versions divergentes : `README.md:142-227`, `scripts/README.md:7-103`, `PROJECT_DOCUMENTATION.md:206-307`, `evaluation_performance_scenario/README.md:7-39`) ; une seule description de M1–M4 (cinq endroits, quatre formules différentes : pondérations 0,35/0,20/0,35/0,10 vs 0,5/0/0,5/0, M3 « % dans la tolérance » vs `exp(−MAE/0,8)`, M2 ratio vs F1, M4 « proportion du temps imparti » vs `1 − d/1500`).
- Retirer les références à des fichiers absents : `analyze_gaze_directional.py`, `compute_high_level_features_old_gaze.py`, `main_old_gaze.py`, `pls_sem_vr_old_gaze.py`, `build_inv_variable_inventory_old_gaze.py`, `ci_multimodal_features_dimensions.csv`, `FORMULES_VARIABLES_CLES.md`, `report_ci_group_pdf.py`, `scripts/rapport/main.py` (v1), `rapport/v1/`, `cmd mkv to mp4.txt`, `hlf/fallback_audit_report.md`, `correction_s1/s2.csv`.
- Corriger : « No hardcoded paths » (`README.md:233`), « exclusions appliquées à toutes les étapes » (trois README ; appliquées seulement dans HLF), « pruning |r| > 0,80 » (code 0,85), `hlf_availability_summary.csv` (code `high_level_features_missingness.csv`), `INV/gaze/` (code `INV/gaze_directional/`), « CSV `;` et `,` » (vrai des entrées, faux des sorties), `participation_entropy` (colonne `audio_participation_entropy`), `--effort-mode` défaut, aide `--fdr`, 4 modes documentés sur 9 et 8 options non documentées du rapport, `v2/README.md` « dérivée de v1 » et « exclusion ICC », `MIRAGE_SOCIOGRAM_NOTES.md` § 3 (`collaboration_proxy_score`) et § 4 (options manquantes), `analyse_questionnaire/README.md` (noms de fichiers et options obsolètes), `compute_cfactor_population.py` attend `c_scores_with_tasks_allowed.csv` que `TCI.py` nomme `{stem}_with_tasks.csv`.
- Dater et actualiser `PROJECT_DOCUMENTATION.md` (« 2026-04-07 », n=19/PC=7/VR=12, S1 « 18 éléments » vs 16 tables) et `PROJECT_CONTEXT.md` (260 lignes de journal de retouches de diagrammes à déplacer dans le CHANGELOG du rapport) ; `analyse_inv/CHANGELOG.md` (deux entrées « MOD-10 », assertion anti-régression annoncée mais jamais exécutée, « prints ASCII » faux).
- Ajouter : `docs/INPUT_FORMATS.md` décrivant les entrées attendues (table du § 2.2) et le lien avec les sorties de BIM_Project_VR ; `docs/HOWTO_RUN.md` de bout en bout (ingestion → INV → performance → rapport) ; la double passe `--group-scope allowed/all` du c-factor.

---

## 4. Séquencement proposé

| Lot | Contenu | Dépendances | Effort indicatif |
| --- | --- | --- | --- |
| **1. Déboucher la chaîne BIM → TRACE** | C1, C2, C3 (lecteur CSV Unity commun + `ingest_bim_vr.py`), C6 (bip), C7 (origines temporelles du sociogramme), P0 `run_inv.py` (chemin corrigé, double `--out`, codes retour), tests sur fixtures BIM | aucune ; une session réelle à trois casques pour valider | 3 à 4 jours |
| **2. Corriger les calculs INV** | P0 gaze (`pct_dir_valid`, dénominateurs), HLF (`participation_entropy`, NaN PC, nom trompeur), P1 entrées (coercition texte, interpolation visage, VAD unique, `inf`) | lot 1 (lecteur commun) | 2 jours, puis recalcul complet des HLF |
| **3. Corriger le scoring de performance** | P0 S2 (`.ps1`, regex hôte, M1 atomique, 2D/3D), M2/M3 tolérance, R7, exclusions, parseur unique tolérant, évaluateur S3/VR pour XP3 avec sa solution de référence, `run_perf_eval.py` multiplateforme | solution XP3 à établir avec l'équipe | 3 jours |
| **4. Corriger le rapport et les statistiques** | P0 rapport (`_read_csv`, familles FDR, `PROJECT_ROOT/results`, scores PC, stepwise, réseau, ICC promise, diagrammes, bootstraps SEM, `bim065`), P1 statistiques (règle FDR, critères ICC, backend unique, garde-fous d'effectifs, polices PDF) | lots 2 et 3 (données recalculées) | 5 jours, puis régénération du rapport et comparaison avant/après |
| **5. Structure** | découpe de `main.py`, mutualisation `common/`, fusion des évaluateurs, paquet installable, `logging`, configuration des seuils, orchestrateur unique | lot 4 (ne pas restructurer avant d'avoir figé les corrections) | 5 à 8 jours |
| **6. Hygiène, nettoyage, documentation** | P3 (dépendances, licence, CITATION, CI, `.gitattributes`, xlsx → csv, identifiants), P4 (suppressions), P5 (documents) | peut démarrer en parallèle du lot 1 pour P3/P4 ; P5 en dernier | 2 à 3 jours |

Règle à appliquer à chaque lot : un commit par point, test de non-régression ajouté avec la correction, et pour les
lots 2 à 4 un tableau « valeur avant / valeur après » sur le jeu de données existant, archivé dans `results/`,
puisque plusieurs de ces corrections changent des chiffres déjà rapportés.

---

## 5. Annexes

### 5.1 Sorties intermédiaires de TRACE (pour mémoire)

`audio_features.csv` (`,`/`.`), `gaze_directional/ALL_metrics_{overall,pairs,participants,windows}.csv`,
`face_emotion_metrics_all.csv` (`utf-8-sig`), `high_level_features{,_audit,_missingness}.csv`,
`results_inv_structure{,_vr_only}/{with,without}_pruning/`, `inv_pruned_features.csv`, `inv_dimensions.csv`,
`performance_{VR,PC}/S{1,2}/bimNNN/{consigne,performance}/*.json`, `c_scores*.csv`, `riedl_*.csv`,
`rapport_v2/*.pdf`, `visualisation_sociale/<grp>/{window_summary,node_metrics,edge_metrics}.csv`.

### 5.2 Scripts PowerShell de performance

`S1/PC/run_perf_s1_PC.ps1`, `S1/VR/run_perf_s1_vr.ps1`, `S2/PC/run_perf_s2_PC.ps1`, `S2/VR/run_perf_s2_VR.ps1` :
chemins `D:\DATA_E2` et `D:\Analyse_donnee\Longitudinale\…`, chemins relatifs `.\Longitudinale\scripts\…` qui ne
correspondent pas à l'arborescence du dépôt, regex de groupes différentes PC/VR, S2 VR non parsable. À remplacer
par le lot 3.

### 5.3 Graphes Dynamo

`script_revit/export.S1.dyn` (S1 : `ElementId;Type;X_m;Y_m;Z_m;ElementName`) et `export.S2.dyn`
(S2 : `ElementId;Type;CenterX_m;CenterY_m;CenterZ_m;SizeX_m;SizeY_m;SizeZ_m;ElementName`), chemin de sortie
`D:\data_e2\export.csv` codé dans le graphe : à documenter et à paramétrer.

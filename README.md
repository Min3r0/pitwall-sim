# pitwall-sim

Simulateur de stratégie de course F1 à partir de vraies données.

## Sources de données

| Source | Accès | Saisons | Option |
|---|---|---|---|
| [OpenF1](https://openf1.org) (par défaut) | gratuit, sans compte | 2023 et après | `--source openf1` |
| [FastF1](https://docs.fastf1.dev) | compte **F1TV Access** payant | 2018 et après | `--source fastf1` |

Les deux sources sont converties au même format de tours, donc le modèle et le
simulateur ne dépendent pas de la source. Les réponses OpenF1 sont gardées en
cache dans `~/.cache/pitwall-openf1` : une course déjà chargée ne refait aucun appel.

## Étape 1 : modèle de temps au tour

```
temps = base + rythme_pilote + carburant × tours_restants
      + écart_pneu[mélange] + dégradation[mélange] × âge (+ terme âge² optionnel)
```

Le modèle est ajusté sur les tours « propres » d'une course (sans arrêt, hors
SC/VSC, hors 1er tour, sans tours anormalement lents). La perte au stand est
mesurée sur les vrais arrêts : tour d'entrée + tour de sortie − 2 × rythme normal.

### Installation

Toujours dans un environnement virtuel `.venv` (déjà ignoré par git), pour ne
rien installer dans le Python du système.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Si PowerShell refuse d'exécuter `Activate.ps1`, autorise les scripts locaux une
fois pour ton compte :
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Le préfixe `(.venv)` dans le terminal indique que l'environnement est actif.
Pour le quitter : `deactivate`.

### Connexion au compte Formula 1 (seulement avec `--source fastf1`)

Depuis octobre 2026, Formula 1 exige une authentification pour ses données de
chronométrage, y compris pour les courses passées. FastF1 (≥ 3.9) demande donc
de se connecter avec un compte **F1TV Access** (ou une offre supérieure). Un
compte F1 gratuit ne suffit pas. Voir la [documentation FastF1](https://docs.fastf1.dev/api_reference/accounts_auth.html).

Au premier chargement, FastF1 demande l'e-mail puis le mot de passe dans le
terminal (le mot de passe ne s'affiche pas pendant la saisie, c'est normal).
On peut aussi se connecter à l'avance :

```bash
python -m fastf1 auth f1tv --authenticate   # se connecter
python -m fastf1 auth f1tv --status         # vérifier la connexion
```

Le jeton est gardé en local environ 4 jours, puis il faut se reconnecter.
FastF1 n'enregistre jamais le mot de passe. Les données déjà téléchargées
restent dans le cache et se rechargent sans connexion.

**Sécurité :** ne mets jamais ton identifiant ni ton mot de passe dans le code,
dans un fichier du dépôt ou dans un `.env` committé. Si tu préfères les
variables d'environnement `F1_USERNAME` / `F1_PASSWORD`, définis-les seulement
dans ton terminal.

### Utilisation

```bash
python -m pitwall.fit --year 2025 --gp Monza --driver LEC                  # OpenF1
python -m pitwall.fit --year 2025 --gp Monza --driver LEC --source fastf1  # F1TV
python -m pitwall.fit --year 2025 --gp 5 --quadratic       # manche n°5, dégradation non linéaire
python -m pitwall.fit --demo                               # course factice, sans Internet
python -m pytest -q                                        # tests
```

Le premier chargement d'une course prend quelques secondes à une minute, ensuite
elle est en cache. Le graphique de contrôle est écrit dans `outputs/`.

Si l'effet carburant estimé paraît absurde (négatif ou > 0,1 s/tour), fixe-le
avec `--fuel 0.06`.

## Étape 2 : simulation de course et recherche de stratégie

```bash
python -m pitwall.race --year 2025 --gp Monza --driver LEC              # meilleures stratégies + undercut sur la voiture devant
python -m pitwall.race --year 2025 --gp Monza --driver LEC --rival NOR  # undercut sur un rival précis
python -m pitwall.race --year 2025 --gp Monza --driver LEC --lap-step 2 # recherche plus rapide
python -m pitwall.race --demo --driver D05                              # course factice
```

Comment la course est simulée :

- Les **rivaux** refont exactement leur vraie course (temps de passage réels).
- Le **pilote choisi** garde son vrai 1er tour, puis chaque tour vient du modèle
  de l'étape 1 selon la stratégie testée (pneu, âge du pneu, carburant).
- Sous **Safety Car / VSC**, il roule au temps réel du peloton et un arrêt coûte
  environ moitié moins cher.
- **Dépassement** : il faut être au moins 0,6 s plus rapide que la voiture devant
  sur le tour ; sinon on reste derrière, à 0,4 s.
- Le modèle est **calibré** pour que la vraie stratégie du pilote redonne son vrai
  temps de course. Les autres stratégies sont donc comparées à armes égales.
- Stratégies testées : 1 ou 2 arrêts, tous les tours d'arrêt possibles (relais
  d'au moins 6 tours), au moins deux mélanges différents (règlement).

L'**undercut** déplace le 1er arrêt du pilote sur une fenêtre qui couvre son
vrai arrêt et celui du rival (± 4 tours). Pour chaque tour, il indique s'il
s'agit d'un undercut (arrêt avant le rival) ou d'un overcut (après), l'écart au
rival à l'arrivée (positif = devant) et la place finale. La flèche ← marque le
vrai tour d'arrêt.

Limites de cette version : les rivaux ne réagissent pas à la stratégie du
pilote, il n'y a pas de météo, et le pilote garde son vrai départ.

## Étape 3 : tableau de bord

```bash
streamlit run app.py
```

L'app s'ouvre dans le navigateur (http://localhost:8501). Dans la barre latérale,
on choisit la source, la saison, le Grand Prix et le pilote. Trois onglets :

- **Stratégie** : relais réels vs optimaux, temps au tour, position tour par tour,
  classement des meilleures stratégies ;
- **Undercut** : choix du rival (par défaut la voiture devant), écart à l'arrivée
  selon le tour d'arrêt ;
- **Modèle** : carburant, pénalité de départ, précision et courbes de dégradation.

![Onglet Stratégie](docs/apercu-strategie.png)

`http://localhost:8501/?source=demo` ouvre directement la course factice, sans
Internet. Les calculs sont mis en cache : changer d'onglet ou de rival est instantané.

## Étape 4 : saison complète

```bash
python -m pitwall.season --year 2025 --driver LEC
```

Pour chaque course de la saison : stratégie et place réelles, meilleure
stratégie trouvée, places et points gagnés (barème 25-18-15-12-10-8-6-4-2-1,
hors sprints). Le bilan final additionne les points réels et optimaux.

- Les courses où le pilote a roulé sur pneus pluie, ou était absent, sont
  listées mais ignorées dans le bilan.
- Chaque course calculée est gardée en cache (`~/.cache/pitwall-results`) :
  relancer la saison ne recalcule que les nouvelles courses. Une erreur de
  chargement n'est pas mise en cache, elle sera retentée.
- Pour aller plus vite, seul un tour d'arrêt sur deux est testé (`--lap-step 1`
  pour tous les tester).

Dans l'app, l'onglet **Saison** fait la même chose avec une barre de progression,
un graphique place réelle / place optimale et le tableau complet. Compter
quelques minutes pour une première saison complète.

![Onglet Saison](docs/apercu-saison.png)

## Travaux à venir

- **Stratégie sur piste mouillée (prioritaire, gros chantier).** Modéliser les
  intermédiaires et les pneus pluie, puis simuler le moment du passage
  inters ↔ slicks. Pour l'instant, un pilote ayant roulé sur pneus pluie est
  signalé « pluie » et n'est pas simulé.

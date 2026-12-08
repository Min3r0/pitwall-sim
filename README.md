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

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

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

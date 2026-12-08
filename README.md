# pitwall-sim

Simulateur de stratégie de course F1 à partir de vraies données (FastF1).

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

### Utilisation

```bash
python -m pitwall.fit --year 2025 --gp Monza --driver LEC
python -m pitwall.fit --year 2025 --gp 5 --quadratic       # manche n°5, dégradation non linéaire
python -m pitwall.fit --demo                               # course factice, sans Internet
python -m pytest -q                                        # tests
```

Le premier chargement d'une course prend environ une minute, ensuite elle est
en cache (`~/.cache/pitwall-fastf1`). Le graphique de contrôle est écrit dans `outputs/`.

Si l'effet carburant estimé paraît absurde (négatif ou > 0,1 s/tour), fixe-le
avec `--fuel 0.06`.

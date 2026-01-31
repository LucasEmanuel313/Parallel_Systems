3. Entraînement pour l'examen écrit

1) Selon la loi d'Amdhal, si n>>1 et p = 90%:

$$S(n) = \frac{1}{(1 - p) + \frac{p}{n}} = \frac{1}{(1 - 0,9) + 0} = 10$$

2) Pour quel nombre de nœuds de calcul semble raisonnable de prendre pour ne pas trop gaspiller de ressources CPU on peut évaluer l'éfficacité obtenue pour chaque cas en cherchant lesquelles qui restent plus proches de l'efficacité maximale:

$$E(n) = \frac{S(n)}{n} \rightarrow  E(10) \thickapprox 52%$$

Il est donc raisonnable d'avoir jusqu'a 10 nœuds
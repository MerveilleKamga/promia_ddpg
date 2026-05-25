"""
train_dqn.py
Entraîne le DQN sur 300 épisodes.
"""

import numpy as np
import matplotlib.pyplot as plt
import random
import torch
from env_robot import RobotEnv
from dqn_agent import AgentDQN

# Fixer le hasard (résultats reproductibles)
GRAINE = 42
np.random.seed(GRAINE)
random.seed(GRAINE)
torch.manual_seed(GRAINE)

# Créer le monde et le cerveau du robot
env = RobotEnv()
agent = AgentDQN()

# Listes pour stocker les résultats
recompenses = []
succes = []
nb_pas = []

print("Entraînement du DQN (300 épisodes)")
print("-" * 50)

# Boucle principale
for ep in range(300):
    etat = env.reset()
    rec_totale = 0
    pas = 0

    # Un épisode complet
    while True:
        action = agent.choisir_action(etat)
        etat_suiv, recompense, fini = env.step(action)
        agent.memoriser(etat, action, recompense, etat_suiv, fini)
        agent.apprendre()
        etat = etat_suiv
        rec_totale += recompense
        pas += 1
        if fini:
            break

    # Enregistrer les résultats de l'épisode
    recompenses.append(rec_totale)
    succes.append(1 if recompense >= 100 else 0)
    nb_pas.append(pas)
    agent.reduire_exploration()

    # Afficher tous les 10 épisodes
    if (ep + 1) % 10 == 0:
        moy = np.mean(recompenses[-10:])
        taux = np.mean(succes[-10:]) * 100
        print(f"Episode {ep+1:3d} | Rec : {moy:7.2f} | Succes : {taux:5.1f}%")

print("-" * 50)
print("Terminé !")

# Sauvegarder
agent.sauvegarder("dqn_modele.pth")
np.save("dqn_recompenses.npy", np.array(recompenses))
np.save("dqn_succes.npy", np.array(succes))
np.save("dqn_pas.npy", np.array(nb_pas))

# Afficher les courbes
fig, ax = plt.subplots(1, 3, figsize=(15, 4))

ax[0].plot(recompenses, 'gray', alpha=0.4)
moy = np.convolve(recompenses, np.ones(20)/20, mode='valid')
ax[0].plot(range(19, len(recompenses)), moy, 'k', linewidth=2)
ax[0].set_title('Récompense par épisode')
ax[0].grid(True)

taux = np.convolve(succes, np.ones(20)/20, mode='valid') * 100
ax[1].plot(range(19, len(succes)), taux, 'k', linewidth=2)
ax[1].set_title('Taux de succès (%)')
ax[1].set_ylim(0, 105)
ax[1].grid(True)

ax[2].plot(nb_pas, 'gray', alpha=0.4)
moy_p = np.convolve(nb_pas, np.ones(20)/20, mode='valid')
ax[2].plot(range(19, len(nb_pas)), moy_p, 'k', linewidth=2)
ax[2].set_title('Nombre de pas par épisode')
ax[2].grid(True)

plt.tight_layout()
plt.savefig("dqn_courbes.png", dpi=100)
plt.show()
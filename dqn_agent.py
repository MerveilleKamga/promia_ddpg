"""
dqn_agent.py
Le cerveau du robot : DQN classique (Wang 2022).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque


# Le réseau de neurones : 11 entrées -> 3 sorties (notes des actions)
class Reseau(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Linear(11, 64)
        self.c2 = nn.Linear(64, 64)
        self.c3 = nn.Linear(64, 3)

    def forward(self, x):
        x = torch.relu(self.c1(x))
        x = torch.relu(self.c2(x))
        return self.c3(x)


# L'agent DQN : il choisit, mémorise et apprend
class AgentDQN:
    def __init__(self):
        # Deux réseaux : un qui apprend, un figé (référence stable)
        self.reseau = Reseau()
        self.reseau_cible = Reseau()
        self.reseau_cible.load_state_dict(self.reseau.state_dict())

        # Pour ajuster les poids du réseau
        self.optim = optim.Adam(self.reseau.parameters(), lr=0.001)

        # La mémoire des 10 000 dernières expériences
        self.memoire = deque(maxlen=10000)

        # Exploration : 100 % au début, 5 % à la fin
        self.epsilon = 1.0
        self.pas = 0

    def choisir_action(self, etat):
        # Au hasard avec une probabilité epsilon (exploration)
        if random.random() < self.epsilon:
            return random.randint(0, 2)
        # Sinon, on choisit la meilleure action (exploitation)
        with torch.no_grad():
            notes = self.reseau(torch.FloatTensor(etat))
        return notes.argmax().item()

    def memoriser(self, etat, action, recompense, etat_suivant, fini):
        self.memoire.append((etat, action, recompense, etat_suivant, fini))

    def apprendre(self):
        # Pas assez d'expériences pour apprendre
        if len(self.memoire) < 64:
            return

        # Tirer 64 expériences au hasard
        batch = random.sample(self.memoire, 64)
        etats, actions, recompenses, etats_suivants, finis = zip(*batch)

        etats = torch.FloatTensor(np.array(etats))
        actions = torch.LongTensor(actions)
        recompenses = torch.FloatTensor(recompenses)
        etats_suivants = torch.FloatTensor(np.array(etats_suivants))
        finis = torch.FloatTensor(finis)

        # Note actuelle (réseau principal)
        notes = self.reseau(etats).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Note cible (réseau figé) — formule de Bellman
        with torch.no_grad():
            notes_suiv = self.reseau_cible(etats_suivants).max(1)[0]
            cibles = recompenses + 0.99 * notes_suiv * (1 - finis)

        # Calcul de l'erreur et mise à jour
        perte = nn.MSELoss()(notes, cibles)
        self.optim.zero_grad()
        perte.backward()
        self.optim.step()

        # Synchroniser le réseau cible tous les 100 pas
        self.pas += 1
        if self.pas % 100 == 0:
            self.reseau_cible.load_state_dict(self.reseau.state_dict())

    def reduire_exploration(self):
        self.epsilon = max(0.05, self.epsilon * 0.995)

    def sauvegarder(self, chemin):
        torch.save(self.reseau.state_dict(), chemin)

    def charger(self, chemin):
        self.reseau.load_state_dict(torch.load(chemin))
"""
ddpg_agent.py - Version corrigée
DDPG amélioré avec taux d'apprentissage plus bas et démarrage prudent.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque


class Acteur(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Linear(11, 64)
        self.c2 = nn.Linear(64, 64)
        self.c3 = nn.Linear(64, 2)

    def forward(self, x):
        x = torch.relu(self.c1(x))
        x = torch.relu(self.c2(x))
        return torch.tanh(self.c3(x))


class Critique(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Linear(11 + 2, 64)
        self.c2 = nn.Linear(64, 64)
        self.c3 = nn.Linear(64, 1)

    def forward(self, etat, action):
        x = torch.cat([etat, action], dim=-1)
        x = torch.relu(self.c1(x))
        x = torch.relu(self.c2(x))
        return self.c3(x)


class AgentDDPG:
    def __init__(self):
        self.acteur = Acteur()
        self.acteur_cible = Acteur()
        self.acteur_cible.load_state_dict(self.acteur.state_dict())

        self.critique = Critique()
        self.critique_cible = Critique()
        self.critique_cible.load_state_dict(self.critique.state_dict())

        # CORRECTION 1 : taux d'apprentissage plus bas
        self.optim_acteur = optim.Adam(self.acteur.parameters(), lr=0.0001)
        self.optim_critique = optim.Adam(self.critique.parameters(), lr=0.0005)

        self.memoire = deque(maxlen=10000)

        # CORRECTION 2 : bruit qui décroit plus lentement
        self.bruit = 1.0
        self.pas = 0

        # CORRECTION 3 : phase d'exploration pure au début
        self.pas_exploration = 2000

    def choisir_action(self, etat):
        # Phase initiale : actions complètement aléatoires
        if self.pas < self.pas_exploration:
            return np.random.uniform(-1.0, 1.0, size=2)

        with torch.no_grad():
            etat_t = torch.FloatTensor(etat).unsqueeze(0)
            action = self.acteur(etat_t).squeeze(0).numpy()
        action = action + np.random.normal(0, self.bruit, size=2)
        action = np.clip(action, -1.0, 1.0)
        return action

    def memoriser(self, etat, action, recompense, etat_suivant, fini):
        self.memoire.append((etat, action, recompense, etat_suivant, fini))

    def apprendre(self):
        # CORRECTION 4 : attendre d'avoir assez d'expériences
        if len(self.memoire) < 1000:
            self.pas += 1
            return

        batch = random.sample(self.memoire, 64)
        etats, actions, recompenses, etats_suivants, finis = zip(*batch)

        etats = torch.FloatTensor(np.array(etats))
        actions = torch.FloatTensor(np.array(actions))
        recompenses = torch.FloatTensor(recompenses).unsqueeze(1)
        etats_suivants = torch.FloatTensor(np.array(etats_suivants))
        finis = torch.FloatTensor(finis).unsqueeze(1)

        # Mise à jour du critique
        with torch.no_grad():
            actions_suiv = self.acteur_cible(etats_suivants)
            bruit_cible = torch.randn_like(actions_suiv) * 0.1
            bruit_cible = torch.clamp(bruit_cible, -0.3, 0.3)
            actions_suiv = torch.clamp(actions_suiv + bruit_cible, -1.0, 1.0)

            notes_suiv = self.critique_cible(etats_suivants, actions_suiv)
            cibles = recompenses + 0.99 * notes_suiv * (1 - finis)

        notes = self.critique(etats, actions)
        perte_critique = nn.MSELoss()(notes, cibles)
        self.optim_critique.zero_grad()
        perte_critique.backward()
        # CORRECTION 5 : limiter la taille des gradients
        torch.nn.utils.clip_grad_norm_(self.critique.parameters(), 1.0)
        self.optim_critique.step()

        # Mise à jour de l'acteur (moins fréquente : tous les 2 pas)
        if self.pas % 2 == 0:
            perte_acteur = -self.critique(etats, self.acteur(etats)).mean()
            self.optim_acteur.zero_grad()
            perte_acteur.backward()
            torch.nn.utils.clip_grad_norm_(self.acteur.parameters(), 1.0)
            self.optim_acteur.step()

            # Mise à jour douce uniquement quand l'acteur s'update
            self._mise_a_jour_douce(self.acteur, self.acteur_cible)
            self._mise_a_jour_douce(self.critique, self.critique_cible)

        self.pas += 1

    def _mise_a_jour_douce(self, reseau, reseau_cible, tau=0.005):
        for p, p_cible in zip(reseau.parameters(), reseau_cible.parameters()):
            p_cible.data.copy_(tau * p.data + (1 - tau) * p_cible.data)

    def reduire_exploration(self):
        # Décroissance plus douce
        self.bruit = max(0.1, self.bruit * 0.997)

    def sauvegarder(self, chemin):
        torch.save(self.acteur.state_dict(), chemin)

    def charger(self, chemin):
        self.acteur.load_state_dict(torch.load(chemin))
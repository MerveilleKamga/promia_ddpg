"""
env_robot.py
Environnement de simulation 2D avec Lidar et récompense par champ de potentiel.
"""

import numpy as np
import matplotlib.pyplot as plt


class RobotEnv:
    """Environnement de navigation 2D pour un robot mobile."""

    def __init__(self):
        # Taille du monde (10 mètres x 10 mètres)
        self.taille = 10.0

        # Liste des obstacles : (x, y, rayon)
        self.obstacles = [
            (3.0, 3.0, 0.5),
            (7.0, 5.0, 0.7),
            (5.0, 8.0, 0.4),
        ]

        # Position de la cible
        self.cible = np.array([9.0, 9.0])

        # Paramètres du Lidar
        self.n_rayons = 9
        self.portee_max = 5.0

        # Nombre max de pas par épisode
        self.max_pas = 200

        # Initialiser la position du robot
        self.reset()

    def reset(self):
        """Remet le robot à sa position de départ."""
        self.pos = np.array([0.5, 0.5])
        self.angle = 0.0
        self.pas = 0
        return self._etat()

    def _lidar(self):
        """Simule un Lidar avec n_rayons rayons en éventail."""
        distances = []
        for i in range(self.n_rayons):
            a = self.angle - np.pi / 2 + i * np.pi / (self.n_rayons - 1)
            d_min = self.portee_max

            for (ox, oy, r) in self.obstacles:
                dx = ox - self.pos[0]
                dy = oy - self.pos[1]
                proj = dx * np.cos(a) + dy * np.sin(a)
                if proj > 0:
                    perp = abs(dx * np.sin(a) - dy * np.cos(a))
                    if perp < r:
                        d_obs = proj - np.sqrt(r ** 2 - perp ** 2)
                        if d_obs > 0:
                            d_min = min(d_min, d_obs)

            distances.append(d_min)
        return np.array(distances)

    def _etat(self):
        """Retourne ce que le robot perçoit (11 valeurs)."""
        lidar = self._lidar()
        d_cible = np.linalg.norm(self.cible - self.pos)
        angle_cible = np.arctan2(
            self.cible[1] - self.pos[1],
            self.cible[0] - self.pos[0]
        ) - self.angle
        return np.concatenate([lidar, [d_cible, angle_cible]])

    def step(self, action):
        """Exécute une action et retourne (nouvel_etat, recompense, fini)."""
        d_avant = np.linalg.norm(self.cible - self.pos)

        # Effectuer l'action
        if action == 0:
            self.pos[0] += 0.3 * np.cos(self.angle)
            self.pos[1] += 0.3 * np.sin(self.angle)
        elif action == 1:
            self.angle += 0.3
        elif action == 2:
            self.angle -= 0.3

        self.pas += 1
        d_apres = np.linalg.norm(self.cible - self.pos)

        # Bonus d'arrivée
        if d_apres < 0.5:
            return self._etat(), 100.0, True

        # Pénalité de collision
        lidar = self._lidar()
        d_obstacle_min = lidar.min()
        if d_obstacle_min < 0.2:
            return self._etat(), -50.0, True

        # Récompense par champ de potentiel
        r_progression = (d_avant - d_apres) * 5.0

        if d_obstacle_min < 1.0:
            r_obstacle = -2.0 * (1.0 - d_obstacle_min)
        else:
            r_obstacle = 0.0

        r_temps = -0.1
        recompense = r_progression + r_obstacle + r_temps

        # Fin si trop de pas ou sortie du monde
        fini = (self.pas >= self.max_pas or
                self.pos[0] < 0 or self.pos[0] > self.taille or
                self.pos[1] < 0 or self.pos[1] > self.taille)

        return self._etat(), recompense, fini

    def afficher(self):
        """Affiche l'environnement avec matplotlib."""
        plt.clf()
        plt.xlim(0, self.taille)
        plt.ylim(0, self.taille)

        # Obstacles
        for (ox, oy, r) in self.obstacles:
            cercle = plt.Circle((ox, oy), r, color='black')
            plt.gca().add_patch(cercle)

        # Cible
        plt.plot(self.cible[0], self.cible[1], 'k*', markersize=20)

        # Rayons du Lidar
        lidar = self._lidar()
        for i, d in enumerate(lidar):
            a = self.angle - np.pi / 2 + i * np.pi / (self.n_rayons - 1)
            x_fin = self.pos[0] + d * np.cos(a)
            y_fin = self.pos[1] + d * np.sin(a)
            plt.plot([self.pos[0], x_fin], [self.pos[1], y_fin],
                     'gray', linewidth=0.5, alpha=0.5)

        # Robot
        plt.plot(self.pos[0], self.pos[1], 'bo', markersize=10)

        # Flèche d'orientation
        dx = 0.5 * np.cos(self.angle)
        dy = 0.5 * np.sin(self.angle)
        plt.arrow(self.pos[0], self.pos[1], dx, dy,
                  head_width=0.2, head_length=0.2, fc='blue', ec='blue')

        plt.title('Robot avec Lidar 2D')
        plt.grid(True)
        plt.gca().set_aspect('equal')
        plt.pause(0.05)
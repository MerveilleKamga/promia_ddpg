"""
env_robot_continu.py
Variante de l'environnement avec actions continues pour le DDPG.
"""

import numpy as np
import matplotlib.pyplot as plt


class RobotEnvContinu:
    """Environnement de navigation 2D avec actions continues."""

    def __init__(self):
        self.taille = 10.0
        self.obstacles = [
          (3.0, 3.0, 0.5),
            (7.0, 5.0, 0.7),
            (5.0, 8.0, 0.4)
        ]
        self.cible = np.array([9.0, 9.0])
        self.n_rayons = 9
        self.portee_max = 5.0
        self.max_pas = 200
        self.reset()

    def reset(self):
        self.pos = np.array([0.5, 0.5])
        self.angle = 0.0
        self.pas = 0
        return self._etat()

    def _lidar(self):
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
        lidar = self._lidar()
        d_cible = np.linalg.norm(self.cible - self.pos)
        angle_cible = np.arctan2(
            self.cible[1] - self.pos[1],
            self.cible[0] - self.pos[0]
        ) - self.angle
        return np.concatenate([lidar, [d_cible, angle_cible]])

    def step(self, action):
        """action est un tableau de 2 valeurs : [v, w] entre -1 et 1."""
        d_avant = np.linalg.norm(self.cible - self.pos)

        # Action continue : v est la vitesse linéaire, w la vitesse angulaire
        v = max(0.0, action[0]) * 0.3  # vitesse positive seulement
        w = action[1] * 0.3

        # Le robot avance ET tourne en même temps
        self.pos[0] += v * np.cos(self.angle)
        self.pos[1] += v * np.sin(self.angle)
        self.angle += w

        self.pas += 1
        d_apres = np.linalg.norm(self.cible - self.pos)

        if d_apres < 0.5:
            return self._etat(), 100.0, True

        lidar = self._lidar()
        d_obstacle_min = lidar.min()
        if d_obstacle_min < 0.2:
            return self._etat(), -50.0, True

        r_progression = (d_avant - d_apres) * 5.0

        if d_obstacle_min < 1.0:
            r_obstacle = -2.0 * (1.0 - d_obstacle_min)
        else:
            r_obstacle = 0.0

        r_temps = -0.1
        recompense = r_progression + r_obstacle + r_temps

        fini = (self.pas >= self.max_pas or
                self.pos[0] < 0 or self.pos[0] > self.taille or
                self.pos[1] < 0 or self.pos[1] > self.taille)

        return self._etat(), recompense, fini

    def afficher(self):
        plt.clf()
        plt.xlim(0, self.taille)
        plt.ylim(0, self.taille)
        for (ox, oy, r) in self.obstacles:
            cercle = plt.Circle((ox, oy), r, color='black')
            plt.gca().add_patch(cercle)
        plt.plot(self.cible[0], self.cible[1], 'k*', markersize=20)
        lidar = self._lidar()
        for i, d in enumerate(lidar):
            a = self.angle - np.pi / 2 + i * np.pi / (self.n_rayons - 1)
            x_fin = self.pos[0] + d * np.cos(a)
            y_fin = self.pos[1] + d * np.sin(a)
            plt.plot([self.pos[0], x_fin], [self.pos[1], y_fin],
                     'gray', linewidth=0.5, alpha=0.5)
        plt.plot(self.pos[0], self.pos[1], 'go', markersize=10)
        dx = 0.5 * np.cos(self.angle)
        dy = 0.5 * np.sin(self.angle)
        plt.arrow(self.pos[0], self.pos[1], dx, dy,
                  head_width=0.2, head_length=0.2, fc='green', ec='green')
        plt.title('Robot DDPG (actions continues)')
        plt.grid(True)
        plt.gca().set_aspect('equal')
        plt.pause(0.05)
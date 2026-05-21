import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image


class GridEnvironment:

    def __init__(self, size=25):

        self.size = size

        self.start = (0, 0)

        self.goal = (24, 24)

        self.agent_pos = list(self.start)

        self.previous_distance = None

        self.path = []

        self.goal_reached = False

        self.fig = None
        self.ax = None

        self.robot_angle = 0

        self.robot_img = Image.open("robot.png")

        self.stuck_counter = 0

        self.generate_obstacles()

    # =========================
    # OBSTACLES
    # =========================

    def generate_obstacles(self):

        self.obstacles = []

        fixed_obstacles = [

            (2, 2), (2, 3), (2, 4),

            (7, 5), (8, 5), (9, 5),

            (10, 10), (11, 10), (12, 10),

            (15, 15), (15, 16), (15, 17),

            (20, 5), (21, 5), (22, 5),

            (5, 18), (6, 18), (7, 18),

            (18, 20), (19, 20), (20, 20),

            (12, 3), (12, 4), (12, 5),

            (3, 12), (4, 12), (5, 12)
        ]

        self.obstacles.extend(fixed_obstacles)

    # =========================
    # RESET
    # =========================

    def reset(self):

        self.agent_pos = list(self.start)

        self.path = []
        if self.ax is not None:

            self.ax.clear()

        self.path.append(
            tuple(self.agent_pos)
        )

        self.goal_reached = False

        self.previous_distance = self.distance_to_goal()

        self.stuck_counter = 0

        return self.get_state()

    # =========================
    # DISTANCE
    # =========================

    def distance_to_goal(self):

        x, y = self.agent_pos

        gx, gy = self.goal

        return np.sqrt(
            (gx - x) ** 2 +
            (gy - y) ** 2
        )

    # =========================
    # LIDAR
    # =========================

    def lidar_scan(self):

        distances = []

        x, y = self.agent_pos

        directions = [

            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),

            (-1, -1),
            (-1, 1),
            (1, -1),
            (1, 1)
        ]

        max_distance = 10

        for dx, dy in directions:

            distance = max_distance

            for step in range(1, max_distance + 1):

                nx = x + dx * step
                ny = y + dy * step

                if (
                    nx < 0 or
                    nx >= self.size or
                    ny < 0 or
                    ny >= self.size
                ):

                    distance = step
                    break

                if (nx, ny) in self.obstacles:

                    distance = step
                    break

            distances.append(
                distance / max_distance
            )

        return distances

    # =========================
    # STATE
    # =========================

    def get_state(self):

        robot_x, robot_y = self.agent_pos

        goal_x, goal_y = self.goal

        dx_goal = goal_x - robot_x
        dy_goal = goal_y - robot_y

        lidar = self.lidar_scan()

        state = [

            robot_x / self.size,
            robot_y / self.size,

            dx_goal / self.size,
            dy_goal / self.size
        ]

        state.extend(lidar)

        return np.array(
            state,
            dtype=np.float32
        )
    # =========================
    # APF GUIDANCE
    # =========================

    def compute_apf_bonus(self):

        lidar = self.lidar_scan()

        min_lidar = min(lidar)

        bonus = 0

        # proche obstacle
        if min_lidar < 0.2:

            bonus -= 3

        # espace libre
        elif min_lidar > 0.5:

            bonus += 1

        return bonus

    # =========================
    # STEP
    # =========================

    def step(self, action):

        x, y = self.agent_pos

        dx = 0
        dy = 0

        if abs(action[0]) > abs(action[1]):

            dx = int(np.sign(action[0]))

        else:

            dy = int(np.sign(action[1]))

        # orientation
        if dx == 1:
            self.robot_angle = -90

        elif dx == -1:
            self.robot_angle = 90

        elif dy == 1:
            self.robot_angle = 0

        elif dy == -1:
            self.robot_angle = 180

        new_x = x + dx
        new_y = y + dy

        # murs
        if new_x < 0 or new_x >= self.size:

            return self.get_state(), -100, True

        if new_y < 0 or new_y >= self.size:

            return self.get_state(), -100, True

        # obstacle
        if (new_x, new_y) in self.obstacles:

            return self.get_state(), -150, True

        old_distance = self.distance_to_goal()

        self.agent_pos = [new_x, new_y]

        self.path.append((new_x, new_y))

        new_distance = self.distance_to_goal()

        # GOAL
        if (new_x, new_y) == self.goal:

            self.goal_reached = True

            return self.get_state(), 5000, True

        # =========================
        # RL REWARD
        # =========================

        reward = -2

        progress = (
            old_distance -
            new_distance
        )

        reward += progress * 25

        # light APF guidance
        reward += self.compute_apf_bonus() * 0.05

        # anti oscillation
        if len(self.path) > 4:

            if self.path[-1] == self.path[-3]:

                reward -= 30

                self.stuck_counter += 1

            else:

                self.stuck_counter = 0

        # trop bloqué
        if self.stuck_counter >= 5:

            return self.get_state(), -200, True

        return self.get_state(), reward, False

    # =========================
    # DRAW ROBOT
    # =========================

    def draw_robot(self):

        rotated = self.robot_img.rotate(
            self.robot_angle,
            expand=True
        )

        imagebox = OffsetImage(
            rotated,
            zoom=0.02
        )

        ab = AnnotationBbox(

            imagebox,

            (
                self.agent_pos[1] + 0.02,
                self.agent_pos[0] + 0.02
            ),

            frameon=False,
            pad=0
        )

        self.ax.add_artist(ab)

    # =========================
    # RENDER
    # =========================

    def render(self):

        if self.fig is None:

            self.fig, self.ax = plt.subplots(
                figsize=(10, 10)
            )

        self.ax.clear()
        self.ax.cla()

        grid = np.zeros((self.size, self.size))

        # obstacles
        for obs in self.obstacles:

            grid[obs] = 1

        # path
        for p in self.path:

            grid[p] = 2

        cmap = colors.ListedColormap([
            'white',
            'black',
            'lightblue'
        ])

        self.ax.imshow(grid, cmap=cmap)

        self.draw_robot()

        # goal
        gx, gy = self.goal

        self.ax.scatter(

            gy,
            gx,

            s=180,

            c='lime',

            marker='*',

            edgecolors='black',

            linewidths=1,

            zorder=999
        )

        self.ax.grid(True)

        self.ax.set_xticks(range(self.size))
        self.ax.set_yticks(range(self.size))

        self.ax.set_title(
            "DDPG Robot Navigation"
        )

        plt.pause(0.01)

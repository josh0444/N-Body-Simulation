import pygame
import pygame.surfarray
import sys
import math
import random
import numpy as np
import numba
import time

objects = []
SCREEN_HEIGHT = 1080
SCREEN_WIDTH = 1920
G = 1
MAX_NODES = 100000

def calc_centre_of_mass_pos(objects: list) -> tuple:
    total_x_moment = 0
    total_y_moment = 0
    total_mass = 0

    for object in objects:
        total_x_moment += object.mass * object.xpos
        total_y_moment += object.mass * object.ypos

        total_mass += object.mass


    centre_of_mass_x = total_x_moment/total_mass
    centre_of_mass_y = total_y_moment/total_mass

    return (centre_of_mass_x, centre_of_mass_y)

@numba.njit()
def build_quadtree_arrays(root):
    nodes = []
    node_map = {}

    def traverse(node):
        idx = len(nodes)
        nodes.append(node)
        node_map[node] = idx
        if node.divided:
            for child in node.children:
                traverse(child)

    traverse(root)

    n = len(nodes)
    centers_x = np.zeros(n, dtype=np.float64)
    centers_y = np.zeros(n, dtype=np.float64)
    masses = np.zeros(n, dtype=np.float64)
    widths = np.zeros(n, dtype=np.float64)
    children = -np.ones((n, 4), dtype=np.int64)  # -1 means no child

    for node in nodes:
        idx = node_map[node]
        centers_x[idx] = node.center_of_mass[0]
        centers_y[idx] = node.center_of_mass[1]
        masses[idx] = node.total_mass
        widths[idx] = node.boundary.width

        if node.divided:
            for i, child in enumerate(node.children):
                children[idx, i] = node_map[child]

    return centers_x, centers_y, masses, widths, children

@numba.njit
def compute_force_from_tree_numba(
    centers_x, centers_y,
    masses, widths,
    children,
    node_idx,
    tx, ty, tmass,
    theta=0.7,
    softening=5.0
):
    dx = centers_x[node_idx] - tx
    dy = centers_y[node_idx] - ty
    dist_sq = dx * dx + dy * dy + softening * softening
    dist = np.sqrt(dist_sq)
    s = widths[node_idx]

    if children[node_idx, 0] == -1 or (s / dist) < theta:
        if dist == 0.0 or masses[node_idx] < 1e-8 or dist_sq < 1e-4:
            return 0.0, 0.0
        force_mag = G * tmass * masses[node_idx] / (dist_sq * dist)
        return -force_mag * dx, -force_mag * dy

    fx_total, fy_total = 0.0, 0.0
    for i in range(4):
        c = children[node_idx, i]
        if c != -1 and masses[c] > 0:
            fx, fy = compute_force_from_tree_numba(
                centers_x, centers_y,
                masses, widths,
                children,
                c,
                tx, ty, tmass,
                theta, softening
            )
            fx_total += fx
            fy_total += fy
    return fx_total, fy_total

@numba.njit(parallel=True)
def compute_forces_bulk_numba(
    centers_x, centers_y,
    masses, widths,
    children,
    particle_x, particle_y, particle_masses,
    theta=0.5,
    softening=5.0
):
    n = len(particle_x)
    forces = np.zeros((n, 2), dtype=np.float64)
    for i in numba.prange(n):
        fx, fy = compute_force_from_tree_numba(
            centers_x, centers_y,
            masses, widths,
            children,
            0,  # start at root
            particle_x[i], particle_y[i], particle_masses[i],
            theta, softening
        )
        forces[i, 0] = fx
        forces[i, 1] = fy
    return forces
class Object:

    def __init__(self, radius: float, colour: list, mass: float, centre_pos: tuple) -> None:
        self.radius = radius
        self.mass = mass
        self.base_colour = colour
        self.colour = colour
        self.centre_pos = centre_pos

        self.non_collision_pos = (0,0)

        self.xpos = centre_pos[0]
        self.ypos = centre_pos[1]
        self.xvel = 0
        self.yvel = 0
        self.xaccel = 0
        self.yaccel = 0

        self.trail = [(centre_pos)]

    def calc_forces_on_object(self, root_tree_node):
        return compute_force_from_tree_numba(root_tree_node, self)



    def move(self, xforce: float, yforce: float, dt=0.5):
        self.xaccel = xforce / self.mass
        self.yaccel = yforce / self.mass

        # First velocity half-step
        self.xvel += 0.5 * self.xaccel * dt
        self.yvel += 0.5 * self.yaccel * dt

        # Update position
        self.xpos += self.xvel * dt
        self.ypos += self.yvel * dt


    def draw_trail(self, screen):
        if len(self.trail) > 200: # TRAIL SHORTER
            self.trail.pop(0)

        if int(self.xpos) != int(self.trail[-1][0]) or int(self.ypos) != int(self.trail[-1][1]):
            self.trail.append((self.xpos, self.ypos))

        for dot in self.trail:
            pygame.draw.rect(screen, ((self.colour[0], self.colour[1], self.colour[2])), pygame.Rect(dot[0], dot[1], 1, 1), 1)

def init_quadtree_arrays(max_nodes=MAX_NODES):
    node_x = np.zeros(max_nodes)
    node_y = np.zeros(max_nodes)
    node_w = np.zeros(max_nodes)
    node_h = np.zeros(max_nodes)

    center_x = np.zeros(max_nodes)
    center_y = np.zeros(max_nodes)
    total_mass = np.zeros(max_nodes)

    children = -np.ones((max_nodes, 4), dtype=np.int64)
    has_particle = np.zeros(max_nodes, dtype=np.bool_)

    particle_x = np.zeros(max_nodes)
    particle_y = np.zeros(max_nodes)
    particle_mass = np.zeros(max_nodes)

    return (node_x, node_y, node_w, node_h,
            center_x, center_y, total_mass,
            children, has_particle,
            particle_x, particle_y, particle_mass)

@numba.njit
def get_quadrant(x, y, w, h, px, py):
    mid_x = x + w / 2
    mid_y = y + h / 2
    return (0 if py < mid_y else 2) + (1 if px > mid_x else 0)

@numba.njit
def subdivide_node(node_idx,
                   node_x, node_y, node_w, node_h,
                   children, next_node_idx):

    x = node_x[node_idx]
    y = node_y[node_idx]
    w = node_w[node_idx]
    h = node_h[node_idx]
    hw = w / 2
    hh = h / 2

    for i in range(4):
        cx = x + (i % 2) * hw
        cy = y + (i // 2) * hh
        child_idx = next_node_idx
        next_node_idx += 1

        node_x[child_idx] = cx
        node_y[child_idx] = cy
        node_w[child_idx] = hw
        node_h[child_idx] = hh
        children[node_idx, i] = child_idx

    return next_node_idx

@numba.njit
def insert(node_idx, px, py, pmass,
           node_x, node_y, node_w, node_h,
           center_x, center_y, total_mass,
           children, has_particle,
           particle_x, particle_y, particle_mass,
           next_node_idx):

    # Check bounds
    x = node_x[node_idx]
    y = node_y[node_idx]
    w = node_w[node_idx]
    h = node_h[node_idx]
    if not (x <= px <= x + w and y <= py <= y + h):
        return False, next_node_idx

    # If node is empty, insert directly
    if not has_particle[node_idx] and children[node_idx, 0] == -1:
        has_particle[node_idx] = True
        particle_x[node_idx] = px
        particle_y[node_idx] = py
        particle_mass[node_idx] = pmass
        total_mass[node_idx] = pmass
        center_x[node_idx] = px
        center_y[node_idx] = py
        return True, next_node_idx

    # If not subdivided, subdivide and reinsert existing object
    if children[node_idx, 0] == -1:
        next_node_idx = subdivide_node(
            node_idx, node_x, node_y, node_w, node_h, children, next_node_idx
        )
        # Reinsert old object
        old_px = particle_x[node_idx]
        old_py = particle_y[node_idx]
        old_mass = particle_mass[node_idx]
        has_particle[node_idx] = False
        quadrant = get_quadrant(x, y, w, h, old_px, old_py)
        child_idx = children[node_idx, quadrant]
        _, next_node_idx = insert(
            child_idx, old_px, old_py, old_mass,
            node_x, node_y, node_w, node_h,
            center_x, center_y, total_mass,
            children, has_particle,
            particle_x, particle_y, particle_mass,
            next_node_idx
        )

    # Insert new object
    quadrant = get_quadrant(x, y, w, h, px, py)
    child_idx = children[node_idx, quadrant]
    success, next_node_idx = insert(
        child_idx, px, py, pmass,
        node_x, node_y, node_w, node_h,
        center_x, center_y, total_mass,
        children, has_particle,
        particle_x, particle_y, particle_mass,
        next_node_idx
    )

    if success:
        # Update mass and center of mass
        old_mass = total_mass[node_idx]
        cx_old = center_x[node_idx]
        cy_old = center_y[node_idx]
        new_mass = old_mass + pmass
        center_x[node_idx] = (cx_old * old_mass + px * pmass) / new_mass
        center_y[node_idx] = (cy_old * old_mass + py * pmass) / new_mass
        total_mass[node_idx] = new_mass

    return success, next_node_idx


def main():

    start = None

    pygame.init()
    pygame.font.init()
    my_font = pygame.font.SysFont("Comic Sans MS", 15)
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("Gravity simulation")
    clock = pygame.time.Clock()
    num_particles = 1000
    colour = [200, 200, 200]

    CENTER_X = SCREEN_WIDTH // 2
    CENTER_Y = SCREEN_HEIGHT // 2
    CIRCLE_RADIUS = 50  # radius of spawning circle


    for i in range(num_particles):


        angle = 2 * math.pi * i / num_particles  # evenly spaced
        r = CIRCLE_RADIUS + random.uniform(-5, 5)  # small jitter

        xpos = CENTER_X + r * math.cos(angle)
        ypos = CENTER_Y + r * math.sin(angle)

        # Optional: give initial velocity tangential to the circle
        vx = -math.sin(angle) * 2  # tweak speed as needed
        vy = math.cos(angle) * 2

        mass = random.uniform(1.0, 1.0)

        objects.append(Object(mass, colour[:], mass,(xpos, ypos)))
        objects[i].xvel = vx
        objects[i].yvel = vy


        colour[0] += random.randint(0, 55)
        colour[1] += random.randint(0, 55)
        colour[2] += random.randint(0, 55)

        if colour[0] > 255:
            colour[0] = 200
        if colour[1] > 255:
            colour[1] = 200
        if colour[2] > 255:
            colour[2] = 200



    centre_of_mass_start_pos = calc_centre_of_mass_pos(objects)
    begin_simulation = False


    while True:


        screen.fill((0,0,0))

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                sys.exit(0)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    sys.exit(0)
                if event.key == pygame.K_SPACE:
                    begin_simulation = True
                    if not start:
                        start = time.perf_counter()

        if begin_simulation:


             #Create flat quadtree arrays
            (node_x, node_y, node_w, node_h,
             center_x, center_y, total_mass,
             children, has_particle,
             particle_x, particle_y, particle_mass) = init_quadtree_arrays()

            #Initialize root node
            node_x[0] = 0.0
            node_y[0] = 0.0
            node_w[0] = SCREEN_WIDTH
            node_h[0] = SCREEN_HEIGHT
            next_node_idx = 1

            for obj in objects:
                success, next_node_idx = insert(
                    0, obj.xpos, obj.ypos, obj.mass,
                    node_x, node_y, node_w, node_h,
                    center_x, center_y, total_mass,
                    children, has_particle,
                    particle_x, particle_y, particle_mass,
                    next_node_idx
                )

                # Compute forces for all particles at once
            particle_x = np.array([obj.xpos for obj in objects], dtype=np.float64)
            particle_y = np.array([obj.ypos for obj in objects], dtype=np.float64)
            particle_masses = np.array([obj.mass for obj in objects], dtype=np.float64)
            forces = compute_forces_bulk_numba(
                center_x, center_y, total_mass, node_w, children,
                particle_x, particle_y, particle_masses,
                theta=0.5, softening=5.0
            )

            # Move and draw objects
            for i, obj in enumerate(objects):
                x, y = int(obj.xpos), int(obj.ypos)
                mass = min(255, int(obj.mass))
                color = obj.colour
                pygame.draw.circle(screen, color, (x, y), mass)


                obj.move(-forces[i, 0], -forces[i, 1])


            '''
             # ERROR / CENTRE OF MASS STUFF
            centre_of_mass_pos = calc_centre_of_mass_pos(objects)
            #pygame.draw.circle(screen, (0,0,225), centre_of_mass_pos, 4)
            error = math.sqrt((centre_of_mass_pos[0] - centre_of_mass_start_pos[0]) ** 2 + (
                        centre_of_mass_pos[1] - centre_of_mass_start_pos[1]) ** 2)

            #pygame.draw.line(screen, (150, 150, 225), centre_of_mass_pos, centre_of_mass_start_pos, 2)
            text_surface = my_font.render(str(round(error, 1)), False, (255,255,255))
            #centre on line connecting centre of mass at start and now
            text_pos = ((centre_of_mass_start_pos[0] + centre_of_mass_pos[0])/2, (centre_of_mass_start_pos[1] + centre_of_mass_pos[1])/2 - 20)
            screen.blit(text_surface, text_pos)



            #num_particles_surface = my_font.render(((f"Number of particles: {str(num_particles)}")), False, (255,255,255))
            #screen.blit(num_particles_surface, (10, 5))
            '''



        pygame.display.flip()
        clock.tick(60)





if __name__ == '__main__':
   main()




import math
import random
import time
from scipy.spatial import KDTree

class RRTNode:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.parent = None
        self.cost = 0.0

class SafeCBFRRTStar:
    def __init__(self, start, goal, occupancy_map, safety_field,
                 safety_weight=0.5, kappa=3.0, target_speed_ms=0.5, step_size_px=10.0,
                 max_iter=3000, rewire_after_goal=300, do_cbf=True):
        
        self.start = RRTNode(start[0], start[1])
        self.goal = RRTNode(goal[0], goal[1])
        self.map = occupancy_map
        self.psf = safety_field
        self.step_size = step_size_px
        self.max_iter = max_iter
        self.rewire_after_goal = rewire_after_goal
        
        self.do_cbf = do_cbf
        self.kappa = kappa
        self.v = target_speed_ms
        self.c = safety_weight

        self.tree = [self.start]
        self._tree_positions = [[self.start.x, self.start.y]]
        self._kd_tree = KDTree(self._tree_positions)
        self._kd_stale_count = 0
        self._KD_REBUILD_EVERY = 20

        self.metrics = {
            'col_rej': 0,
            'cbf_rej': 0,
            'total_samples': 0,
            'accepted': 0,
            'time_s': 0.0
        }

    def _maybe_rebuild_kd(self):
        self._kd_stale_count += 1
        if self._kd_stale_count >= self._KD_REBUILD_EVERY:
            self._kd_tree = KDTree(self._tree_positions)
            self._kd_stale_count = 0

    def _add_node(self, node):
        self.tree.append(node)
        self._tree_positions.append([node.x, node.y])
        self._maybe_rebuild_kd()

    def distance_pixels(self, n1, n2):
        return math.hypot(n1.x - n2.x, n1.y - n2.y)

    def get_random_node(self):
        if random.random() < 0.30:
            return RRTNode(self.goal.x, self.goal.y)
        return RRTNode(
            random.randint(0, self.map.width - 1),
            random.randint(0, self.map.height - 1)
        )

    def get_nearest_node(self, rand_node):
        _, idx = self._kd_tree.query([rand_node.x, rand_node.y])
        return self.tree[idx]

    def steer(self, from_node, to_node):
        dist = self.distance_pixels(from_node, to_node)
        if dist <= self.step_size:
            return RRTNode(to_node.x, to_node.y)
        theta = math.atan2(to_node.y - from_node.y, to_node.x - from_node.x)
        return RRTNode(
            from_node.x + self.step_size * math.cos(theta),
            from_node.y + self.step_size * math.sin(theta)
        )

    def get_near_nodes(self, new_node):
        num_nodes = len(self.tree)
        gamma = 25.0 * self.step_size
        radius_formula = gamma * math.sqrt(math.log(num_nodes) / num_nodes)
        search_radius = min(max(radius_formula, self.step_size * 1.5), self.step_size * 5.0)
        
        idxs = self._kd_tree.query_ball_point([new_node.x, new_node.y], search_radius)
        return [self.tree[i] for i in idxs]

    def edge_cost_weighted(self, n1, n2):
        dist_px = self.distance_pixels(n1, n2)
        length_m = dist_px * self.map.resolution
        
        if not self.do_cbf:
            return length_m
            
        samples = max(5, int(dist_px / 2.0))
        h_sum = 0.0
        for i in range(samples):
            t = i / max(1, samples - 1)
            px = n1.x + t * (n2.x - n1.x)
            py = n1.y + t * (n2.y - n1.y)
            h_sum += self.psf.get_h(px, py)
            
        mean_h = h_sum / samples
        mean_h = max(1e-5, min(1.0, mean_h))
        return self.c * length_m + (1.0 - self.c) * (1.0 / mean_h)

    def plan(self):
        t0 = time.time()
        goal_node = None
        iterations_since_goal = 0

        for i in range(self.max_iter):
            rnd_node = self.get_random_node()
            nearest_node = self.get_nearest_node(rnd_node)
            new_node = self.steer(nearest_node, rnd_node)
            self.metrics['total_samples'] += 1

            if not self.map.is_line_free(nearest_node.x, nearest_node.y, new_node.x, new_node.y):
                self.metrics['col_rej'] += 1
                continue

            if self.do_cbf and not self.psf.is_edge_cbf_safe(nearest_node.x, nearest_node.y, new_node.x, new_node.y, self.v, self.kappa):
                self.metrics['cbf_rej'] += 1
                continue

            self.metrics['accepted'] += 1
            near_nodes = self.get_near_nodes(new_node)
            
            new_node.parent = nearest_node
            new_node.cost = nearest_node.cost + self.edge_cost_weighted(nearest_node, new_node)

            for near_node in near_nodes:
                if self.map.is_line_free(near_node.x, near_node.y, new_node.x, new_node.y):
                    if not self.do_cbf or self.psf.is_edge_cbf_safe(near_node.x, near_node.y, new_node.x, new_node.y, self.v, self.kappa):
                        c = near_node.cost + self.edge_cost_weighted(near_node, new_node)
                        if c < new_node.cost:
                            new_node.parent = near_node
                            new_node.cost = c

            self._add_node(new_node)

            for near_node in near_nodes:
                if self.map.is_line_free(new_node.x, new_node.y, near_node.x, near_node.y):
                    if not self.do_cbf or self.psf.is_edge_cbf_safe(new_node.x, new_node.y, near_node.x, near_node.y, self.v, self.kappa):
                        c = new_node.cost + self.edge_cost_weighted(new_node, near_node)
                        if c < near_node.cost:
                            near_node.parent = new_node
                            near_node.cost = c

            if self.distance_pixels(new_node, self.goal) <= self.step_size:
                if self.map.is_line_free(new_node.x, new_node.y, self.goal.x, self.goal.y):
                    if not self.do_cbf or self.psf.is_edge_cbf_safe(new_node.x, new_node.y, self.goal.x, self.goal.y, self.v, self.kappa):
                        gc = new_node.cost + self.edge_cost_weighted(new_node, self.goal)
                        if goal_node is None or gc < goal_node.cost:
                            self.goal.parent = new_node
                            self.goal.cost = gc
                            goal_node = self.goal

            if goal_node is not None:
                iterations_since_goal += 1
                if iterations_since_goal >= self.rewire_after_goal:
                    break

        self.metrics['time_s'] = time.time() - t0

        if goal_node is None:
            return []

        path = []
        current = goal_node
        while current is not None:
            path.append(current)
            current = current.parent
            
        return path[::-1]
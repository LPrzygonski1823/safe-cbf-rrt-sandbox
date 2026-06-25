import os
import cv2
import yaml
import math
import numpy as np

from poisson_safety_field import PoissonSafetyField
from safe_cbf_rrt import SafeCBFRRTStar

class LiveCBFRRTStar(SafeCBFRRTStar):
    def __init__(self, window_name="RRT* Live", *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.window_name = window_name
        self.display_img = self._prepare_background()
        
    def _prepare_background(self):
        h_norm = np.clip(self.psf.h / (np.max(self.psf.h) + 1e-9), 0.0, 1.0)
        heatmap = cv2.applyColorMap((h_norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
        
        obstacle_mask = self.map.grid < 127
        heatmap[obstacle_mask] = [0, 0, 0] 
        
        status_text = "CBF: ON" if self.do_cbf else "CBF: OFF"
        text_color = (0, 255, 0) if self.do_cbf else (0, 0, 255)
        cv2.putText(heatmap, status_text, (self.map.width - 150, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, text_color, 2)
        
        return heatmap

    def plan_live(self, draw_every=20):
        cv2.circle(self.display_img, (int(self.start.x), int(self.start.y)), 6, (0, 255, 0), -1)
        cv2.circle(self.display_img, (int(self.goal.x), int(self.goal.y)), 6, (0, 0, 255), -1)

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

            cv2.line(self.display_img, 
                     (int(new_node.x), int(new_node.y)), 
                     (int(new_node.parent.x), int(new_node.parent.y)), 
                     (255, 150, 0), 1)

            for near_node in near_nodes:
                if self.map.is_line_free(new_node.x, new_node.y, near_node.x, near_node.y):
                    if not self.do_cbf or self.psf.is_edge_cbf_safe(new_node.x, new_node.y, near_node.x, near_node.y, self.v, self.kappa):
                        c = new_node.cost + self.edge_cost_weighted(new_node, near_node)
                        if c < near_node.cost:
                            near_node.parent = new_node
                            near_node.cost = c
                            
                            cv2.line(self.display_img, 
                                     (int(near_node.x), int(near_node.y)), 
                                     (int(near_node.parent.x), int(near_node.parent.y)), 
                                     (0, 255, 255), 1)

            if self.distance_pixels(new_node, self.goal) <= self.step_size:
                if self.map.is_line_free(new_node.x, new_node.y, self.goal.x, self.goal.y):
                    if not self.do_cbf or self.psf.is_edge_cbf_safe(new_node.x, new_node.y, self.goal.x, self.goal.y, self.v, self.kappa):
                        gc = new_node.cost + self.edge_cost_weighted(new_node, self.goal)
                        if goal_node is None or gc < goal_node.cost:
                            self.goal.parent = new_node
                            self.goal.cost = gc
                            goal_node = self.goal
                            print(f"[{self.window_name}] Goal reached at iteration {i} (Cost: {gc:.2f})")

            if i % draw_every == 0:
                cv2.imshow(self.window_name, self.display_img)
                if cv2.waitKey(1) & 0xFF == 27: 
                    break

            if goal_node is not None:
                iterations_since_goal += 1
                if iterations_since_goal >= self.rewire_after_goal:
                    break

        if goal_node is not None:
            current = goal_node
            path = []
            while current is not None:
                path.append(current)
                if current.parent is not None:
                    cv2.line(self.display_img, 
                             (int(current.x), int(current.y)), 
                             (int(current.parent.x), int(current.parent.y)), 
                             (0, 0, 255), 3)
                current = current.parent
                
            cv2.imshow(self.window_name, self.display_img)
            print(f"[{self.window_name}] Planning complete. Press ANY KEY in the image window to continue.")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            return path[::-1]
            
        print(f"[{self.window_name}] Failed to find path.")
        cv2.destroyAllWindows()
        return []

class SandboxOccupancyMap:
    def __init__(self, yaml_path):
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)
            
        self.resolution = data['resolution']
        map_dir = os.path.dirname(os.path.abspath(yaml_path))
        img_path = os.path.join(map_dir, data['image'])
        
        grid_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if grid_img is None:
            raise FileNotFoundError(f"Cannot load image from {img_path}")
            
        self.height, self.width = grid_img.shape
        self.grid = np.zeros((self.height, self.width), dtype=np.uint8)
        self.grid[grid_img > 240] = 255 

    def is_pixel_free(self, px, py):
        if px < 0 or px >= self.width or py < 0 or py >= self.height:
            return False
        return self.grid[py, px] == 255

    def is_line_free(self, x1, y1, x2, y2):
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        sx = 1 if x1 < x2 else -1
        sy = 1 if y1 < y2 else -1
        err = dx - dy
        
        while True:
            if not self.is_pixel_free(x1, y1):
                return False
            if x1 == x2 and y1 == y2:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x1 += sx
            if e2 < dx:
                err += dx
                y1 += sy
        return True

def main():
    yaml_filepath = "first_map.yaml" 
    
    print("Loading map and computing Poisson Safety Field...")
    occ_map = SandboxOccupancyMap(yaml_filepath)
    psf = PoissonSafetyField(occ_map, obstacle_bc_scale=15.0)

    start_px = (20, 20)
    goal_px = (180, 280)
    
    print("\n--- Running Run 1: Standard RRT* (No CBF) ---")
    planner_std = LiveCBFRRTStar(
        window_name="Standard RRT* (No CBF)",
        start=start_px, 
        goal=goal_px, 
        occupancy_map=occ_map, 
        safety_field=psf,
        safety_weight=0.0, 
        kappa=0.99, 
        target_speed_ms=2.0, 
        step_size_px=8.0, 
        max_iter=10000, 
        do_cbf=False
    )
    planner_std.plan_live(draw_every=15)

    print("\n--- Running Run 2: Safe-CBF-RRT* ---")
    planner_cbf = LiveCBFRRTStar(
        window_name="Safe-CBF-RRT* Live",
        start=start_px, 
        goal=goal_px, 
        occupancy_map=occ_map, 
        safety_field=psf,
        safety_weight=0.9, 
        kappa=0.99, 
        target_speed_ms=2.0, 
        step_size_px=8.0, 
        max_iter=10000, 
        do_cbf=True
    )
    planner_cbf.plan_live(draw_every=15)

if __name__ == '__main__':
    main()
import os
import cv2
import yaml
import math
import numpy as np
import matplotlib.pyplot as plt

from poisson_safety_field import PoissonSafetyField
from safe_cbf_rrt import SafeCBFRRTStar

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

def calculate_metrics(path, metrics, psf):
    if not path:
        return 0.0, 0.0, 1.0
        
    length_m = 0.0
    h_sum = 0.0
    
    for i in range(len(path) - 1):
        n1, n2 = path[i], path[i+1]
        dist_px = math.hypot(n2.x - n1.x, n2.y - n1.y)
        length_m += dist_px * psf.resolution
        h_sum += psf.get_h(n1.x, n1.y)
        
    h_sum += psf.get_h(path[-1].x, path[-1].y)
    mean_h = h_sum / len(path)
    
    rej_ratio = 0.0
    if metrics['total_samples'] > 0:
        rej_ratio = (metrics['col_rej'] + metrics['cbf_rej']) / metrics['total_samples']
        
    return length_m, mean_h, rej_ratio

def plot_tree_and_path(ax, planner, title, path, psf):
    ax.imshow(psf.h, cmap='viridis', origin='lower', alpha=0.8)
    
    # Plot obstacle mask overlay
    obstacle_mask = np.ma.masked_where(planner.map.grid > 127, planner.map.grid == 0)
    ax.imshow(obstacle_mask, cmap='gray', origin='lower', alpha=1.0)

    # Plot tree edges
    for node in planner.tree:
        if node.parent:
            ax.plot([node.x, node.parent.x], [node.y, node.parent.y], color='gray', alpha=0.3, linewidth=0.5)

    # Plot final path
    if path:
        px = [n.x for n in path]
        py = [n.y for n in path]
        ax.plot(px, py, color='red', linewidth=2.5, label='Path')
        
    ax.scatter(planner.start.x, planner.start.y, color='green', s=50, label='Start', zorder=5)
    ax.scatter(planner.goal.x, planner.goal.y, color='blue', s=50, label='Goal', zorder=5)
    
    ax.set_title(title)
    ax.legend()

def main():
    # UPDATE THIS PATH TO YOUR YAML FILE
    yaml_filepath = "first_map.yaml" 
    
    print("Loading map...")
    occ_map = SandboxOccupancyMap(yaml_filepath)
    psf = PoissonSafetyField(occ_map, obstacle_bc_scale=15.0)

    start_px = (20, 20)
    goal_px = (360, 340)
    
    print("\n--- Running Standard RRT* (No CBF) ---")
    planner_std = SafeCBFRRTStar(
        start=start_px, goal=goal_px, occupancy_map=occ_map, safety_field=psf,
        step_size_px=8.0, max_iter=10000, do_cbf=False
    )
    path_std = planner_std.plan()
    len_std, h_std, rej_std = calculate_metrics(path_std, planner_std.metrics, psf)
    print(f"Path Length: {len_std:.2f} m | Mean h: {h_std:.4f} | Rejection Ratio: {rej_std*100:.1f}%")

    print("\n--- Running Safe-CBF-RRT* ---")
    planner_cbf = SafeCBFRRTStar(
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
    
    path_cbf = planner_cbf.plan()
    len_cbf, h_cbf, rej_cbf = calculate_metrics(path_cbf, planner_cbf.metrics, psf)
    print(f"Path Length: {len_cbf:.2f} m | Mean h: {h_cbf:.4f} | Rejection Ratio: {rej_cbf*100:.1f}%")

    print("\nGenerating visualization...")
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    title_std = f"Standard RRT*\nL={len_std:.2f}m, h={h_std:.4f}, Rej={rej_std*100:.1f}%"
    plot_tree_and_path(axes[0], planner_std, title_std, path_std, psf)
    
    title_cbf = f"Safe-CBF-RRT*\nL={len_cbf:.2f}m, h={h_cbf:.4f}, Rej={rej_cbf*100:.1f}%"
    plot_tree_and_path(axes[1], planner_cbf, title_cbf, path_cbf, psf)

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()
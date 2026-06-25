import cv2
import numpy as np
import math
from scipy.sparse import lil_matrix, diags
from scipy.sparse.linalg import spsolve
import logging

class PoissonSafetyField:
    def __init__(self, occupancy_map, obstacle_bc_scale=10.0, outer_bc=(0.0, 0.0)):
        self.map = occupancy_map
        self.resolution = occupancy_map.resolution 
        self.obstacle_bc_scale = obstacle_bc_scale
        self.outer_bc = outer_bc
        
        self.h = None
        self.dhdx = None
        self.dhdy = None

        self.logger = logging.getLogger('PoissonSafetyField')
        self._build_field()

    def _build_field(self):
        self.logger.info("Building Poisson Safety Field (PSF)...")
        ny, nx = self.map.height, self.map.width
        
        # Create binary masks (free space vs obstacles)
        free_mask = self.map.grid > 127
        obstacle_mask = ~free_mask
        
        # Compute distance transform to find outward-pointing vectors from obstacles
        dist_transform = cv2.distanceTransform(
            (free_mask.astype(np.uint8) * 255), 
            cv2.DIST_L2, 
            5
        )
        
        # Calculate gradients of the distance transform to get normal vectors
        grad_y, grad_x = np.gradient(dist_transform)
        
        # Normalize vectors to avoid division by zero
        norm = np.sqrt(grad_x**2 + grad_y**2) + 1e-8
        nx_vec = grad_x / norm
        ny_vec = grad_y / norm

        # Approximate the Laplace vector field 'u' using smoothed normal vectors
        self.logger.info("Approximating the Laplace vector field...")
        u_bc_x = nx_vec * self.obstacle_bc_scale
        u_bc_y = ny_vec * self.obstacle_bc_scale

        ux_smooth = cv2.GaussianBlur(u_bc_x, (15, 15), 0)
        uy_smooth = cv2.GaussianBlur(u_bc_y, (15, 15), 0)
        
        # Source term for the Poisson equation: f = -||u||
        f_field = np.sqrt(ux_smooth**2 + uy_smooth**2)
        
        # Solve the Poisson equation for the scalar potential h
        self.logger.info("Solving the Poisson equation for potential h...")
        self.h = self._solve_poisson_sparse(free_mask, f_field)

        # Calculate spatial gradients of h in metric units
        self.logger.info("Calculating spatial metric gradients...")
        self.dhdy, self.dhdx = np.gradient(self.h, self.resolution, self.resolution)
        
        # Clean up numerical artifacts
        self.h = np.nan_to_num(self.h, nan=0.0)
        self.dhdx = np.nan_to_num(self.dhdx, nan=0.0)
        self.dhdy = np.nan_to_num(self.dhdy, nan=0.0)
        self.h = np.maximum(self.h, 0.0)
        
        self.logger.info("PSF generation complete.")

    def _solve_poisson_sparse(self, free_mask, source_field):
        ny, nx = free_mask.shape
        N = nx * ny
        
        dx = self.resolution
        inv_dx2 = 1.0 / (dx * dx)

        free_flat = free_mask.flatten()
        obstacle_indices = np.where(~free_flat)[0]

        main_diag = np.full(N, -4.0 * inv_dx2)
        main_diag[obstacle_indices] = 1.0

        off_x_right = np.full(N, inv_dx2)
        off_x_right[obstacle_indices] = 0.0
        off_x_right[nx-1::nx] = 0.0 

        off_x_left = np.full(N, inv_dx2)
        off_x_left[obstacle_indices] = 0.0
        off_x_left[0::nx] = 0.0 

        off_y_top = np.full(N, inv_dx2)
        off_y_top[obstacle_indices] = 0.0

        off_y_bot = np.full(N, inv_dx2)
        off_y_bot[obstacle_indices] = 0.0

        A = diags(
            [main_diag, off_x_right[:-1], off_x_left[1:], off_y_top[:-nx], off_y_bot[nx:]], 
            [0, 1, -1, nx, -nx], 
            format='csr'
        )

        b = -source_field.flatten()
        b[obstacle_indices] = 0.0

        h_flat = spsolve(A, b)
        h_grid = h_flat.reshape((ny, nx))
        
        return h_grid

    def get_h(self, px, py):
        px = float(np.clip(px, 0, self.map.width - 1.001))
        py = float(np.clip(py, 0, self.map.height - 1.001))
        x0, y0 = int(px), int(py)
        x1, y1 = min(x0 + 1, self.map.width - 1), min(y0 + 1, self.map.height - 1)
        tx, ty = px - x0, py - y0

        v00, v10 = self.h[y0, x0], self.h[y0, x1]
        v01, v11 = self.h[y1, x0], self.h[y1, x1]
        
        return (1 - tx) * (1 - ty) * v00 + tx * (1 - ty) * v10 + (1 - tx) * ty * v01 + tx * ty * v11

    def get_gradient(self, px, py):
        px = float(np.clip(px, 0, self.map.width - 1.001))
        py = float(np.clip(py, 0, self.map.height - 1.001))
        x0, y0 = int(px), int(py)
        x1, y1 = min(x0 + 1, self.map.width - 1), min(y0 + 1, self.map.height - 1)
        tx, ty = px - x0, py - y0

        dx00, dx10 = self.dhdx[y0, x0], self.dhdx[y0, x1]
        dx01, dx11 = self.dhdx[y1, x0], self.dhdx[y1, x1]
        dhdx_val = (1 - tx) * (1 - ty) * dx00 + tx * (1 - ty) * dx10 + (1 - tx) * ty * dx01 + tx * ty * dx11

        dy00, dy10 = self.dhdy[y0, x0], self.dhdy[y0, x1]
        dy01, dy11 = self.dhdy[y1, x0], self.dhdy[y1, x1]
        dhdy_val = (1 - tx) * (1 - ty) * dy00 + tx * (1 - ty) * dy10 + (1 - tx) * ty * dy01 + tx * ty * dy11

        return dhdx_val, dhdy_val

    def is_edge_cbf_safe(self, px1, py1, px2, py2, target_speed_ms, kappa, num_samples=8):
        length_px = math.hypot(px2 - px1, py2 - py1)
        if length_px < 1e-9: 
            return True

        dir_x = (px2 - px1) / length_px
        dir_y = (py2 - py1) / length_px

        for i in range(num_samples):
            t = i / max(1, num_samples - 1)
            px = px1 + t * (px2 - px1)
            py = py1 + t * (py2 - py1)

            h_val = self.get_h(px, py)
            dhdx, dhdy = self.get_gradient(px, py)
            
            lie_derivative = dhdx * dir_x + dhdy * dir_y
            h_dot = target_speed_ms * lie_derivative
            
            if h_dot + kappa * h_val < 0.0:
                return False
                
        return True
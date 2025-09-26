import numpy as np
import cv2
from scipy.special import expit
import taichi as ti

# Initialize Taichi
ti.init(arch=ti.cuda)

@ti.data_oriented
class GrayScottSimulation:
    def __init__(self, width=120, height=600):
        self.width = width
        self.height = height
        
        self.F = 0.056  # feed rate
        self.k = 0.062  # kill rate
        self.Du = 0.28  # diffusion rate for U
        self.Dv = 0.1   # diffusion rate for V

        self.dt = 0.3  # time step
        self.param_step = 0.01  # parameter adjustment step
        self.display_interval = 100  # frames between display updates
        
        self.steepness = 5.0  # sigmoid steepness for color mapping
        
        # Initialize taichi fields
        self.U = ti.field(dtype=ti.f32, shape=(width, height))
        self.V = ti.field(dtype=ti.f32, shape=(width, height))
        self._initialize_fields()
    
    def _initialize_fields(self):
        self._fill_random()
    
    @ti.kernel
    def _fill_random(self):
        for i in range(self.width):
            for j in range(self.height):
                self.U[i, j] = 1.0
                self.V[i, j] = 0.28 * ti.random(ti.f32)
    
    @ti.kernel
    def _simulation_step(self):
        for i in range(self.width):
            for j in range(self.height):
                # periodic-boundary laplacian
                u_left =  self.U[i-1, j] if i > 0             else self.U[self.width-1, j]
                u_right = self.U[i+1, j] if i < self.width-1  else self.U[0, j]
                u_up =    self.U[i, j-1] if j > 0             else self.U[i, self.height-1]
                u_down =  self.U[i, j+1] if j < self.height-1 else self.U[i, 0]
                laplacian_u = u_left + u_right + u_up + u_down - 4.0 * self.U[i, j]
                
                v_left =  self.V[i-1, j] if i > 0             else self.V[self.width-1, j]
                v_right = self.V[i+1, j] if i < self.width-1  else self.V[0, j]
                v_up =    self.V[i, j-1] if j > 0             else self.V[i, self.height-1]
                v_down =  self.V[i, j+1] if j < self.height-1 else self.V[i, 0]
                laplacian_v = v_left + v_right + v_up + v_down - 4.0 * self.V[i, j]
                
		# Diffusion-reaction PDE simulation
                u_val = self.U[i, j]
                v_val = self.V[i, j]
                reaction = u_val * v_val * v_val
                
                du_dt = (self.Du * laplacian_u - reaction + 
                        self.F * (1.0 - u_val)) * self.dt
                dv_dt = (self.Dv * laplacian_v + reaction - 
                        v_val * (self.F + self.k)) * self.dt
                
                self.U[i, j] += du_dt
                self.V[i, j] += dv_dt
    
    def _to_uint8(self, array): # converts float field to an image-like format
        return (255 * expit((array - 0.5) * self.steepness)).astype(np.uint8)
    
    def _handle_keyboard_input(self, key):
        if key == ord('a'):  # Decrease feed rate
            self.F = max(0.0, self.F - self.param_step)
            print(f"Feed rate: {self.F:.4f}")
            
        elif key == ord('d'):  # Increase feed rate
            self.F += self.param_step
            print(f"Feed rate: {self.F:.4f}")
            
        elif key == ord('w'):  # Increase kill rate
            self.k += self.param_step
            print(f"Kill rate: {self.k:.4f}")
            
        elif key == ord('s'):  # Decrease kill rate
            self.k = max(0.0, self.k - self.param_step)
            print(f"Kill rate: {self.k:.4f}")
    
    def run_simulation(self, max_iterations=10000):
        print("  A/D - Decrease/Increase feed rate")
        print("  W/S - Increase/Decrease kill rate")
        print()
        
        frame_count = 0
        
        try:
            for iteration in range(max_iterations):
                self._simulation_step()
                frame_count += 1

                if frame_count % self.display_interval == 0:
                    u_display = self._to_uint8(self.U.to_numpy())
                    cv2.imshow("U field)", u_display)

                    key = cv2.waitKey(1) & 0xFF
                    if key == 27:  # ESC key
                        break
                    else:
                        self._handle_keyboard_input(key)
        
        except KeyboardInterrupt:
            print("\nKeyboard interrupt")
        
        finally:
            final_v = self._to_uint8(self.V.to_numpy())
            final_merged = cv2.merge([final_v, final_v, final_v])
            cv2.imwrite("gray_scott_final.jpg", final_merged)
            print(f"\nFinal state saved as 'gray_scott_final.jpg'")

            cv2.destroyAllWindows()


def main():
    simulation = GrayScottSimulation(width=120, height=600)
    simulation.run_simulation()

if __name__ == "__main__":
    main()
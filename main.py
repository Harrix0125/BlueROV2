import numpy as np
import matplotlib.pyplot as plt
import casadi as cas
import time
from mpl_toolkits.mplot3d import Axes3D

# --- IMPORTS ---
from nmpc_solver import NMPC_solver
from nmpc_params import NMPC_params as MPCC
from utils import robot_plant_step  

def simulation():
    solver = NMPC_solver()

    state_now = np.zeros(12)

    state_target = np.zeros(12)
    state_target[0] = -3.0
    state_target[1] = -1.0
    state_target[2] = 2.0
    state_target[5] = 1.5

    # Storage
    traj_x, traj_y, traj_z = [], [], []
    thrust_history = []
    t0 = time.time()
    t_sum = 0
    t_simulation = 5 #sec
    steps_tot = int(t_simulation /  MPCC.T_s)

    for i in range(steps_tot): # 5 seconds
        t_prec = time.time()
        
        u_optimal = solver.solve(state_now, state_target)
        
        
        state_now = robot_plant_step(state_now, u_optimal, MPCC.T_s)


        traj_x.append(state_now[0])
        traj_y.append(state_now[1])
        traj_z.append(state_now[2])
        thrust_history.append(u_optimal)
        
        dist = np.linalg.norm(state_now[:3] - state_target[:3])
        time_irl = i*MPCC.T_s
        #t = time.time()
        #t_diff = t - t_prec
        #print("at time " + str(time_irl) + "s last step of " + str(MPCC.T_s) + "s did cost" + str(t_diff))
        #t_sum += t_diff
        if dist < 0.05:
            print(f"Target Reached at step {i}!")
            break

    # 3. Plotting
    t_end = time.time()
    t_sum = t_end- t0
    print(str(t_sum) + "s is the total computational time!")
    print("Plotting results...")
    thrust_history = np.array(thrust_history)
    
    fig = plt.figure(figsize=(12, 5))
    
    # Trajectory Plot
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.plot(traj_x, traj_y, traj_z, label='Path')
    ax1.scatter(state_target[0], state_target[1], state_target[2], c='r', marker='x', s=50, label='Target')
    ax1.set_title('3D Path')
    ax1.invert_zaxis()
    ax1.legend()
    
    # Thruster Plot
    ax2 = fig.add_subplot(122)
    for t in range(thrust_history.shape[1]):
        ax2.plot(thrust_history[:, t], label=f'T{t+1}')
    ax2.set_title('Thruster Forces (N)')
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()




if __name__ == "__main__":
    simulation()
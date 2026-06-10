import numpy as np
import matplotlib.pyplot as plt

def numeric(rho, u, e, dt, dx):
    N = len(rho)
    gamma = 1.4 
    
    rho_new = np.zeros_like(rho)
    u_new   = np.zeros_like(u)
    e_new   = np.zeros_like(e)
    
    Flux        = np.zeros_like(rho)
    Flux_energy = np.zeros_like(e)

    # =========================================================================
    # 1. DENSITY ADVECTION (PHASE L1)
    # =========================================================================
    for i in range(0, N-1):
        if u[i] >= 0:
            rho_adv = rho[i]   
        else:        
            rho_adv = rho[i+1] 
        Flux[i] = rho_adv * u[i]

    for i in range(1, N-1):
        rho_new[i] = rho[i] - (dt/dx) * (Flux[i] - Flux[i-1])
        
    rho_new[0]  = 1.0
    rho_new[-1] = 0.125

    # =========================================================================
    # 2. MOMENTUM ADVECTION (PHASE L1 PREDICTOR)
    # =========================================================================
    for i in range(1, N-1):
        # --- Left interface of momentum cell i (located at cell center i) ---
        u_bar_left = 0.5 * (u[i-1] + u[i])
        if u_bar_left >= 0:
            u_adv_left = u[i-1]
        else:
            u_adv_left = u[i]
        flux_m_left = u_adv_left * 0.5 * (Flux[i-1] + Flux[i])

        # --- Right interface of momentum cell i (located at cell center i+1) ---
        u_bar_right = 0.5 * (u[i] + u[i+1])
        if u_bar_right >= 0:
            u_adv_right = u[i]
        else:
            u_adv_right = u[i+1]
        flux_m_right = u_adv_right * 0.5 * (Flux[i] + Flux[i+1])

        rho_half_old = 0.5 * (rho[i] + rho[i+1])
        rho_half_new = 0.5 * (rho_new[i] + rho_new[i+1])
        
        momentum_old = u[i] * rho_half_old
        momentum_new = momentum_old - (dt/dx) * (flux_m_right - flux_m_left)
        u_new[i]     = momentum_new / rho_half_new

    u_new[0]  = 0.0
    u_new[-1] = 0.0

    # =========================================================================
    # 3. ENERGY ADVECTION (PHASE L1 PREDICTOR)
    # =========================================================================
    for i in range(0, N-1):
        if u[i] >= 0:
            e_adv = e[i]     
        else:        
            e_adv = e[i+1]   
        Flux_energy[i] = e_adv * Flux[i]

    for i in range(1, N-1):
        energy_old = e[i] * rho[i]
        energy_new = energy_old - (dt/dx) * (Flux_energy[i] - Flux_energy[i-1])
        e_new[i]   = energy_new / rho_new[i]
    
    e_new[0]  = 1.0 / (1.0 * (gamma - 1.0))
    e_new[-1] = 0.1 / (0.125 * (gamma - 1.0))

    # =========================================================================
    # 4. PRESSURE STEP (PHASE L2 CORRECTOR)
    # =========================================================================
    p = np.zeros_like(rho)
    u_final = np.zeros_like(u)
    e_final = np.zeros_like(e)

    for i in range(0, N):
        p[i] = rho_new[i] * (gamma - 1.0) * e_new[i]

    for i in range(1, N-1):
        rho_half = 0.5 * (rho_new[i] + rho_new[i+1])
        u_final[i] = u_new[i] - (dt/dx) * (p[i+1] - p[i]) / rho_half
        
    u_final[0]  = 0.0
    u_final[-1] = 0.0

    for i in range(1, N-1):
        u_right = u_final[i]   
        u_left  = u_final[i-1] 
        e_final[i] = e_new[i] - (dt / (rho_new[i] * dx)) * p[i] * (u_right - u_left)

    e_final[0]  = 1.0 / (1.0 * (gamma - 1.0))
    e_final[-1] = 0.1 / (0.125 * (gamma - 1.0))
    
    return rho_new, u_final, e_final


# =========================================================================
# SHEET MANDATORY PARAMETERS 
# =========================================================================
x = np.linspace(0, 1, 101)  
dx = x[1] - x[0]
dt = 5e-4                   
t_end = 0.228               
kappa = 1.4                 

rho = np.ones_like(x) * 0.125
u   = np.zeros_like(x)
p_init = np.ones_like(x) * 0.1

mask_left = x <= 0.5
rho[mask_left]    = 1.0
p_init[mask_left] = 1.0

e = p_init / (rho * (kappa - 1.0))

# =========================================================================
# MAIN TIME LOOP
# =========================================================================
t = 0.0
while t < t_end:
    if t + dt > t_end:
        dt = t_end - t
        
    rho, u, e = numeric(rho, u, e, dt, dx)
    t += dt

print(f"Simulation completed successfully at t = {t:.3f} seconds.")

# =========================================================================
# PLOT DISPLAY
# =========================================================================
p_final = rho * (kappa - 1.0) * e

fig, axs = plt.subplots(2, 2, figsize=(11, 7))

axs[0, 0].plot(x, p_final, 'b-')
axs[0, 0].set_ylabel(r'$p(x,t)$')
axs[0, 0].set_xlabel('x')
axs[0, 0].set_xlim([0, 1])
axs[0, 0].set_ylim([0.0, 1.2])

axs[0, 1].plot(x, rho, 'b-')
axs[0, 1].set_ylabel(r'$\rho(x,t)$')
axs[0, 1].set_xlabel('x')
axs[0, 1].set_xlim([0, 1])
axs[0, 1].set_ylim([0.0, 1.2])

axs[1, 0].plot(x, u, 'b-')
axs[1, 0].set_ylabel(r'$u(x,t)$')
axs[1, 0].set_xlabel('x')
axs[1, 0].set_xlim([0, 1])
axs[1, 0].set_ylim([0.0, 1.2])

axs[1, 1].plot(x, e, 'b-')
axs[1, 1].set_ylabel(r'$e(x,t)$')
axs[1, 1].set_xlabel('x')
axs[1, 1].set_xlim([0, 1])
axs[1, 1].set_ylim([1.0, 3.0])

plt.tight_layout()
plt.show()
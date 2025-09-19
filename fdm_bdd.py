"Bounded closed form"

import numpy as np
import matplotlib.pyplot as plt
import math
from matplotlib.ticker import MaxNLocator

doPrint = False#False#True

 # Parameters
A = 1
B = 1
Lx = 1.0
Lz = 1.0
Nx = 30000+1
Nz = 120+1
dx = Lx / (Nx-1)
dz = Lz / (Nz-1)
lmbda = dx/dz
delta = 1/(lmbda ** 2)
delta = 0.0 #uncomment to switch off numerical viscosity term
t = 0.5
Uwind = 2#20.0
v= 0#10
# Grids
x = np.linspace(0, Lx, Nx)
z = np.linspace(0, Lz, Nz)
#print(x, dx)
#print(z, dz)
xx, zz = np.meshgrid(x, z, indexing='ij')
#print(xx, zz)

# ##Constant U0
U0 = Uwind/2.* np.ones((Nx, Nz))   # Background velocity
dU0 = np.zeros((Nx , Nz))


#forcing
R = 30
f_c = 0.008
sig_x = 100
sig_z = 10
z_hub = 40
x_t = Lx / 4

#f = -2 * f_c * U0 * (dU0 - U0 * (zz - z_hub) / (sig_z**2)) \
#    * np.exp(-((xx - x_t)**2) / (sig_x**2)) \
#    * np.exp(-((zz - z_hub)**2) / (sig_z**2))
f = -2 * t * np.cos(t*(xx + zz))
#print(f)

 # Initialize pressure and auxiliary variables
p_init = np.zeros(Nz)
w = np.zeros((Nx,Nz))
u = np.zeros((Nx,Nz))

def printValues(p, w, u, i, j):
    print(f"p[{i+1}, {j}] = {p[i+1, j]:.7f}, w = {w[i+1, j]:.7f}, ")
    p_cf = math.sin(t*((i+1)*dx + j*dz))
    print (f"p_cf[{i+1}, {j}] = {p_cf:.7f}, p_err = {p[i+1, j]-p_cf:.7f}, w_err = {w[i+1, j]+p_cf:.7f}")

 # FDM Solver
def fdm(p_init, w, u, U0, dU0, f, dx, dz, Nx, Nz, A, B, v):
    #p = np.zeros((Nx + 1, Nz))
    p = np.zeros((Nx, Nz)) # make sure we don't use uninitialised values
    p[0, :] = np.sin(t*z)
    w[0, :] = -np.sin(t*z)
    #w and u should be set to 0 for i=0 for all j
    for i in range(0, Nx-1):
         #handle boundary conditions for z=0
         #u[i+1, 0] = 0
         w[i+1, 0] = -math.sin(t*(i+1)*dx)
         p[i+1, 0] = -w[i+1, 0]
         if doPrint: printValues(p, w, u, i, 0)
         
         for j in range(1, Nz - 1): #corresponds to "j = 1" to "j = m-1"
             dw_dz = (w[i, j+1] - w[i, j-1]) / (2 * dz)
             dw_dz_cf = -t * math.cos(t*(i*dx + j*dz))
             d2p_dz2 = (p[i, j+1] - 2*p[i, j] + p[i,j-1])/(dz*dz)
             d2w_dz2 = (w[i, j+1] - 2*w[i, j] + w[i,j-1])/(dz*dz)
             
             #print (f"dw_dz: exact={dw_dz_cf:.7f}, ours={dw_dz:.7f}, err={dw_dz - dw_dz_cf:.7f}")
                    
             #dw_dz = dw_dz_cf #uncomment this line to use closed form value for dw_dz
             #dtau_dz = v * (u[i, j+1] - 2*u[i, j] + u[i, j-1]) / (dz * dz)
             p[i+1, j] = p[i, j] + dx * (
                 (U0[i,j] * dw_dz) - (w[i, j] * dU0[i,j]) - f[i,j] +
                  (delta/2) * dx * d2p_dz2)
             #print(f"p[{i+1}, {j}] = {p[i+1, j]:.4f}")
             
             w[i+1, j] = w[i, j] -(dx/U0[i,j])*(p[i, j+1]-p[i, j-1])/(2*dz) +                 (delta/2) * dx * dx * d2w_dz2
             #u[i+1, j] = u[i,j] - dx*(w[i, j+1] - w[i, j-1])/(2*dz)
             if doPrint: printValues(p, w, u, i, j)

         #now handle z = h (ie j = m)
         j = Nz-1
         #u[i+1, j] = u[i,j]       
         w[i+1, j] =  -math.sin(t*((i+1)*dx + j*dz))
         p[i+1, j] =  -w[i+1, j] 
         if doPrint: printValues(p, w, u, i, j)
           
    return p

 # Run solver
p = fdm(p_init, w, u, U0, dU0, f, dx, dz, Nx, Nz, A, B, v)

 # Plot pressure field
plt.figure(figsize=(8, 5))
plt.imshow(p.T, extent=[0, Lx, 0, Lz], origin='lower', aspect='auto', cmap='viridis')
plt.colorbar(label='Pressure p')
plt.xlabel('x')
plt.ylabel('z')
plt.title('Pressure Field p(x, z) with Turbine Forcing')
plt.tight_layout()
#plt.show()

 # Plot turbine forcing field
plt.figure(figsize=(6, 4))
plt.pcolormesh(x, z, f.T, shading='auto', cmap='coolwarm')
plt.colorbar(label='Forcing f = df/dz')
plt.xlabel('x')
plt.ylabel('z')
plt.title('Turbine Forcing Field')
plt.tight_layout()
#plt.show()

# Plot u field
plt.figure(figsize=(6, 4))
plt.pcolormesh(x, z, u.T, shading='auto', cmap='plasma')
plt.colorbar(label='Velocity component u')
plt.xlabel('x')
plt.ylabel('z')
plt.title('Velocity Field u(x, z)')
plt.tight_layout()
#plt.show()

# Plot w field
plt.figure(figsize=(6, 4))
plt.pcolormesh(x, z, w.T, shading='auto', cmap='inferno')
plt.colorbar(label='Velocity component w')
plt.xlabel('x')
plt.ylabel('z')
plt.title('Velocity Field w(x, z)')
plt.tight_layout()

# --- Plot u and w at selected x ---
x_plot_vals = [Lx / 10., Lx / 4.5, Lx / 4., Lx / 3., Lx / 2.8]
colors = ['r', 'g', 'b', 'k', 'm']

plt.figure(figsize=(8, 6))
for i, x_target in enumerate(x_plot_vals):
    idx = np.argmin(np.abs(x - x_target))
    plt.plot(u[idx, :], z, label=f"x = {x[idx]:.2f}", color=colors[i])
plt.xlabel("u(z)")
plt.ylabel("z")
plt.title("u(z) at selected x positions")
plt.grid()
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
for i, x_target in enumerate(x_plot_vals):
    idx = np.argmin(np.abs(x - x_target))
    plt.plot(p[idx, :], z, label=f"x = {x[idx]:.2f}", color=colors[i])

plt.xlabel("p(z)", fontsize=18)
plt.ylabel("z", fontsize=18)
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
#plt.title("p(z) at selected x positions")
plt.grid()
plt.legend(fontsize=16)

ax = plt.gca()
ax.xaxis.offsetText.set_visible(False) 
ax.yaxis.offsetText.set_visible(False) 

plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
for i, x_target in enumerate(x_plot_vals):
    idx = np.argmin(np.abs(x - x_target))
    plt.plot(w[idx, :], z, label=f"x = {x[idx]:.2f}", color=colors[i])

plt.xlabel("w(z)", fontsize=18)
plt.ylabel("z", fontsize=18)
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
#plt.title("p(z) at selected x positions")
plt.grid()
plt.legend(fontsize=16)

ax = plt.gca()
ax.xaxis.offsetText.set_visible(False)  
ax.yaxis.offsetText.set_visible(False) 

plt.tight_layout()
plt.show()




# --- Print ranges ---

print(f"Velocity u range: min={u.min()}, max={u.max()}")
print(f"Velocity w range: min={w.min()}, max={w.max()}")
print(f"Pressure range: min={p.min()}, max={p.max()}")
print(f"f range: min={f.min()}, max={f.max()}")
#plt.show()




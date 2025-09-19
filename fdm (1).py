import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import math

doPrint = False#False#True

 # Parameters
A = 1
B = 1
Lx = 8000.
Lz = 1000.
#Lx = 1.#8.#8000.
#Lz = 1. #1000.
Nx = 4000+1
Nz = 100+1
dx = Lx / (Nx-1)
dz = Lz / (Nz-1)
lmbda = dx/dz
delta = 1/((lmbda ** 2)*1.00)
delta = 0.0 #uncomment to switch off numerical viscosity term
Uwind = 20.0
v= 10

 # Grids
x = np.linspace(0, Lx, Nx)
z = np.linspace(0, Lz, Nz)
xx, zz = np.meshgrid(x, z, indexing='ij')


# ##Constant U0
U0 = Uwind/2.* np.ones((Nx, Nz))   # Background velocity
dU0 = np.zeros((Nx , Nz))


#forcing
R = 30
f_c = 0.008# * 100
sig_x = 100
sig_z = 10
z_hub = Lz/2#500
#z_hub = 500
#x_t = Lx / 4
x_t = Lx / 2

f = f_c * U0**2         * np.exp(-((xx - x_t)**2) / (sig_x**2))         * np.exp(-((zz - z_hub)**2) / (sig_z**2))

 
 # Initialize pressure and auxiliary variables
p_init = np.zeros(Nz)
w = np.zeros((Nx,Nz))
u = np.zeros((Nx,Nz))

def printValues(p, w, u, i, j):
    print(f"p[{i+1}, {j}] = {p[i+1, j]:.7f}, w = {w[i+1, j]:.7f}, u = {u[i+1, j]:.7f}, ")

 # FDM Solver
def fdm(p_init, w, u, U0, dU0, f, dx, dz, Nx, Nz, A, B, v):
    #p = np.zeros((Nx + 1, Nz))
    p = np.zeros((Nx, Nz)) # make sure we don't use uninitialised values
    p[0, :] = p_init
    #w and u should be set to 0 for i=0 for all j
    for i in range(0, Nx-1):
         #handle boundary conditions for z=0
         u[i+1, 0] = 0
         w[i+1, 0] = 0
         p[i+1, 0] = p[i, 0] + dx* (U0[i,0] *(w[i, 1]/(2*dz))+v*(u[i,1]/(dz*dz))-f[i, 0])
         if doPrint: printValues(p, w, u, i, 0)
         
         for j in range(1, Nz - 1): #corresponds to "j = 1" to "j = m-1"
             dw_dz = (w[i, j+1] - w[i, j-1]) / (2 * dz)
             dtau_dz = v * (u[i, j+1] - 2*u[i, j] + u[i, j-1]) / (dz * dz)
             d2p_dz2 = (p[i, j+1] - 2*p[i, j] + p[i,j-1])/(dz*dz)
             d2w_dz2 = (w[i, j+1] - 2*w[i, j] + w[i,j-1])/(dz*dz)
             d2u_dz2 = (u[i, j+1] - 2*u[i, j] + u[i,j-1])/(dz*dz)
             p[i+1, j] = p[i, j] + dx * (
                 (U0[i,j] * dw_dz) - (w[i, j] * dU0[i,j]) +
                 v*dtau_dz - f[i,j] + (delta/2) * dx * d2p_dz2)
             #print(f"p[{i+1}, {j}] = {p[i+1, j]:.4f}")
             
             w[i+1, j] = w[i, j] -(dx/U0[i,j])*(p[i, j+1]-p[i, j-1])/(2*dz) +                 (delta/2) * dx * dx * d2w_dz2
             u[i+1, j] = u[i,j] - dx*(w[i, j+1] - w[i, j-1])/(2*dz) +                 (delta/2) * dx * dx * d2u_dz2
             if doPrint: printValues(p, w, u, i, j)

          
         #now handle z = h (ie j = m)
         j = Nz-1
         u[i+1, j] = u[i,j]       
         w[i+1, j] = w[i, j] -(dx/U0[i,j])*(U0[i,j]*(2*u[i, j] - u[i, j-1])-p[i, j-1])/(2*dz)          
         p[i+1, j] = U0[i,j] * u[i, j] - dx*(w[i, j] * dU0[i,j] + f[i,j])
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

plt.figure(figsize=(6, 4))
plt.pcolormesh(x, z, w.T, shading='auto', cmap='inferno')
#plt.colorbar(label='Velocity component w')
#plt.xlabel('x')
#plt.ylabel('z')
#plt.title('Velocity Field w(x, z)')
cbar =plt.colorbar()
cbar.ax.tick_params(labelsize=18)
cbar.ax.yaxis.offsetText.set_visible(False)
plt.xlabel('x',fontsize=18)
plt.ylabel('z', fontsize=18)
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
ax = plt.gca()
ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
# Get x-axis range
x_min, x_max = x.min(), x.max()
x_range = x_max - x_min

# Show only the rightmost 5%
plt.xlim(x_max - 0.05 * x_range, x_max)

plt.tight_layout()
# plt.show()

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
    plt.plot(w[idx, :], z, label=f"x = {x[idx]:.2f}", color=colors[i])
plt.xlabel("w(z)")
plt.ylabel("z")
plt.title("w(z) at selected x positions")
plt.grid()
plt.legend()
plt.tight_layout()
plt.show()


print(f"Velocity u range: min={u.min()}, max={u.max()}")
print(f"Velocity w range: min={w.min()}, max={w.max()}")
print(f"Pressure range: min={p.min()}, max={p.max()}")
print(f"f range: min={f.min()}, max={f.max()}")
plt.show()




# Calcul de l'ensemble de Mandelbrot en python
import numpy as np
from dataclasses import dataclass
from PIL import Image
from math import log
from time import time
from mpi4py import MPI
import matplotlib.cm

@dataclass
class MandelbrotSet:
    max_iterations: int
    escape_radius:  float = 2.0

    def convergence(self, c: complex, smooth=False, clamp=True) -> float:
        value = self.count_iterations(c, smooth)/self.max_iterations
        return max(0.0, min(value, 1.0)) if clamp else value

    def count_iterations(self, c: complex,  smooth=False) -> int | float:
        z:    complex
        iter: int

        if c.real*c.real+c.imag*c.imag < 0.0625:
            return self.max_iterations
        if (c.real+1)*(c.real+1)+c.imag*c.imag < 0.0625:
            return self.max_iterations
        if (c.real > -0.75) and (c.real < 0.5):
            ct = c.real-0.25 + 1.j * c.imag
            ctnrm2 = abs(ct)
            if ctnrm2 < 0.5*(1-ct.real/max(ctnrm2, 1.E-14)):
                return self.max_iterations
        
        z = 0
        for iter in range(self.max_iterations):
            z = z*z + c
            if abs(z) > self.escape_radius:
                if smooth:
                    return iter + 1 - log(log(abs(z)))/log(2)
                return iter
        return self.max_iterations

# --- Configurações e MPI ---
mandelbrot_set = MandelbrotSet(max_iterations=50, escape_radius=10)
width, height = 1024, 1024

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# 1. Partição equitativa por linhas
# Cada processo cuidará de um bloco de linhas (height_loc)
height_loc = height // size
scaleX = 3./width
scaleY = 2.25/height

# Matriz local para armazenar as linhas calculadas por este processo
local_convergence = np.empty((height_loc, width), dtype=np.double)

start_time = MPI.Wtime()

# 2. Cálculo das linhas locais
for y_local in range(height_loc):
    # Calcula a coordenada Y global baseada no rank do processo
    y_global = rank * height_loc + y_local
    for x in range(width):
        c = complex(-2. + scaleX * x, -1.125 + scaleY * y_global)
        local_convergence[y_local, x] = mandelbrot_set.convergence(c, smooth=True)

# 3. Reunião dos dados no processo zero
convergence = None
if rank == 0:
    convergence = np.empty((height, width), dtype=np.double)

# Gather coleta as fatias de linhas de todos os processos e as empilha no processo 0
comm.Gather(local_convergence, convergence, root=0)

end_time = MPI.Wtime()

# --- Finalização e Exibição ---
if rank == 0:
    print(f"Temps du calcul parallèle (n={size}): {end_time - start_time:.4f}s")
    
    deb = time()
    # A matriz já está na ordem correta (Linhas, Colunas), não precisa de .T complexo
    image_data = np.uint8(matplotlib.cm.plasma(convergence) * 255)
    image = Image.fromarray(image_data)
    fin = time()
    
    print(f"Temps de constitution de l'image : {fin-deb:.4f}s")
    image.save("mandelbrot.png")
    image.show()






    # Resolution de questions:
    # Question 1:
    '''
    PS C:\Users\lucas\OneDrive\Documentos\Cours_Ensta_2026\travaux_diriges\tp2> mpiexec -n 1 python .\mandelbrot.py
    Temps du calcul parallÞle (n=1): 2.4177s
    Temps de constitution de l'image : 0.0329s
    PS C:\Users\lucas\OneDrive\Documentos\Cours_Ensta_2026\travaux_diriges\tp2> mpiexec -n 2 python .\mandelbrot.py
    Temps du calcul parallÞle (n=2): 1.3526s
    Temps de constitution de l'image : 0.0422s
    PS C:\Users\lucas\OneDrive\Documentos\Cours_Ensta_2026\travaux_diriges\tp2> mpiexec -n 4 python .\mandelbrot.py
    Temps du calcul parallÞle (n=4): 0.8949s
    Temps de constitution de l'image : 0.0714s
    PS C:\Users\lucas\OneDrive\Documentos\Cours_Ensta_2026\travaux_diriges\tp2> mpiexec -n 8 python .\mandelbrot.py
    Temps du calcul parallÞle (n=8): 0.8224s
    Temps de constitution de l'image : 0.1035s
    
    1)
    On observe que le temps de calcul diminue avec l'augmentation du nombre de processus, par contre, le temps de constitution de l'image augmente légèrement. 
    Cela est dû au coût de communication entre les processus lors du `Gather`.
    '''
    
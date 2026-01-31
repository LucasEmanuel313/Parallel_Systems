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
        # Otimização: verifica cardioide e bulbos principais
        if c.real*c.real+c.imag*c.imag < 0.0625: return self.max_iterations
        if (c.real+1)*(c.real+1)+c.imag*c.imag < 0.0625: return self.max_iterations
        if (c.real > -0.75) and (c.real < 0.5):
            ct = c.real-0.25 + 1.j * c.imag
            ctnrm2 = abs(ct)
            if ctnrm2 < 0.5*(1-ct.real/max(ctnrm2, 1.E-14)): return self.max_iterations
        
        z = 0
        for iter in range(self.max_iterations):
            z = z*z + c
            if abs(z) > self.escape_radius:
                if smooth: return iter + 1 - log(log(abs(z)))/log(2)
                return iter
        return self.max_iterations

# --- Configurações MPI ---
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

mandelbrot_set = MandelbrotSet(max_iterations=50, escape_radius=10)
width, height = 1024, 1024
scaleX, scaleY = 3./width, 2.25/height

# 1. Delimitação Estática Cíclica
# Cada processo sabe quantas linhas vai calcular no total
nb_lignes_locales = height // size
# Matriz local para armazenar os resultados das linhas intercaladas
local_convergence = np.empty((nb_lignes_locales, width), dtype=np.double)

start_time = MPI.Wtime()

# O loop usa 'rank' como início e 'size' como passo para saltar as linhas
for i, y_global in enumerate(range(rank, height, size)):
    for x in range(width):
        # Mapeamento do ponto c usando a coordenada global da linha
        c = complex(-2. + scaleX * x, -1.125 + scaleY * y_global)
        local_convergence[i, x] = mandelbrot_set.convergence(c, smooth=True)

# 2. Reunião dos dados
# No processo 0, preparamos um buffer para receber as fatias de todos os processos
gathered_data = None
if rank == 0:
    gathered_data = np.empty((size, nb_lignes_locales, width), dtype=np.double)

# Coleta os blocos de linhas intercaladas
comm.Gather(local_convergence, gathered_data, root=0)

end_time = MPI.Wtime()

# 3. Reconstrução e Salvamento (Apenas Processo 0)
if rank == 0:
    print(f"Questão 1.2 - Repartição Estática Cíclica")
    print(f"Temps de calcul com {size} processos: {end_time - start_time:.4f}s")
    
    # Criamos a matriz final para 'desintercalar' as linhas
    convergence = np.empty((height, width), dtype=np.double)
    for r in range(size):
        # Preenche as posições r, r+size, r+2size... com os dados do processo r
        convergence[r::size, :] = gathered_data[r]
    
    # Geração da imagem
    deb = time()
    image = Image.fromarray(np.uint8(matplotlib.cm.plasma(convergence) * 255))
    fin = time()
    print(f"Temps de constitution de l'image : {fin-deb:.4f}s")
    image.save("mandelbrot_static_cyclic.png")
    print("Imagem 'mandelbrot_static_cyclic.png' gerada com sucesso.")


    '''
PS C:\Users\lucas\OneDrive\Documentos\Cours_Ensta_2026\travaux_diriges\tp2> mpiexec -n 1 python .\mandelbrot_partie2.py
QuestÒo 1.2 - RepartiþÒo Estßtica CÝclica
Temps de calcul com 1 processos: 2.3832s
Temps de constitution de l'image : 0.0316s
Imagem 'mandelbrot_static_cyclic.png' gerada com sucesso.
PS C:\Users\lucas\OneDrive\Documentos\Cours_Ensta_2026\travaux_diriges\tp2> mpiexec -n 2 python .\mandelbrot_partie2.py
QuestÒo 1.2 - RepartiþÒo Estßtica CÝclica
Temps de calcul com 2 processos: 1.3593s
Temps de constitution de l'image : 0.0395s
Imagem 'mandelbrot_static_cyclic.png' gerada com sucesso.
PS C:\Users\lucas\OneDrive\Documentos\Cours_Ensta_2026\travaux_diriges\tp2> mpiexec -n 4 python .\mandelbrot_partie2.py
QuestÒo 1.2 - RepartiþÒo Estßtica CÝclica
Temps de calcul com 4 processos: 0.8384s
Temps de constitution de l'image : 0.0662s
Imagem 'mandelbrot_static_cyclic.png' gerada com sucesso.
PS C:\Users\lucas\OneDrive\Documentos\Cours_Ensta_2026\travaux_diriges\tp2> mpiexec -n 8 python .\mandelbrot_partie2.py
QuestÒo 1.2 - RepartiþÒo Estßtica CÝclica
Temps de calcul com 8 processos: 0.7929s
Temps de constitution de l'image : 0.1260s
Imagem 'mandelbrot_static_cyclic.png' gerada com sucesso.
PS C:\Users\lucas\OneDrive\Documentos\Cours_Ensta_2026\travaux_diriges\tp2>

Q2) Le temps de calcul ne diminue pas significativement entre 4 et 8 processus. Toutefois on observe une légère amélioration.
Cela peut être dû à l'atribuition cyclique qui équilibre mieux la charge de travail entre les processus, evitant ainsi les déséquilibres de charge qui peuvent survenir avec une répartition statique simple.
L'atribuition cyclique permet à chaque processus de traiter des lignes réparties sur toute l'image et donc il est plus probable que chaque processus ait une charge de travail similaire, ce qui améliore l'efficacité globale du calcul parallèle.
    '''
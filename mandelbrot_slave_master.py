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


# Creates master's logic
convergence = None
# ... (classe MandelbrotSet permanece igual)

# Lógica do Mestre (Rank 0)
if rank == 0:
    start_time = MPI.Wtime()
    convergence = np.empty((height, width), dtype=np.double)
    next_line = 0
    lines_received = 0

    # Distribui a carga inicial (uma linha por escravo)
    for slave_rank in range(1, size):
        if next_line < height:
            comm.send({'line_index': next_line}, dest=slave_rank)
            next_line += 1

    # Loop de gerenciamento dinâmico
    while lines_received < height:
        status = MPI.Status() # Objeto para capturar metadados da mensagem
        received_data = comm.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status)
        
        # Correção: Obtém o rank do escravo diretamente do status da mensagem
        source_rank = status.Get_source()
        line_index = received_data['line_index']
        convergence[line_index] = received_data['data']
        lines_received += 1

        # Envia nova tarefa ou sinal de parada
        if next_line < height:
            comm.send({'line_index': next_line}, dest=source_rank)
            next_line += 1
        else:
            comm.send({'line_index': -1}, dest=source_rank)

    # --- Finalização e Exibição ---
    end_time = MPI.Wtime()
    print(f"Temps du calcul parallèle (n={size}): {end_time - start_time:.4f}s")
    
    deb = time()
    # A matriz já está na ordem correta (Linhas, Colunas), não precisa de .T complexo
    image_data = np.uint8(matplotlib.cm.plasma(convergence) * 255)
    image = Image.fromarray(image_data)
    fin = time()
    
    print(f"Temps de constitution de l'image : {fin-deb:.4f}s")
    image.save("mandelbrot.png")
    image.show()

# Lógica dos Escravos
else:
    scaleX, scaleY = 3./width, 2.25/height
    while True:
        received_data = comm.recv(source=0)
        line_index = received_data['line_index']
        
        if line_index == -1: break 
            
        local_line = np.empty(width, dtype=np.double)
        for x in range(width):
            c = complex(-2. + scaleX * x, -1.125 + scaleY * line_index)
            local_line[x] = mandelbrot_set.convergence(c, smooth=True)
            
        # Não é necessário enviar o 'source', o mestre descobre pelo status
        comm.send({'line_index': line_index, 'data': local_line}, dest=0)

'''
PS C:\Users\lucas\OneDrive\Documentos\Cours_Ensta_2026\travaux_diriges\tp2> mpiexec -n 2 python .\mandelbrot_slave_master.py
Temps du calcul parallÞle (n=2): 2.5381s
Temps de constitution de l'image : 0.0534s
PS C:\Users\lucas\OneDrive\Documentos\Cours_Ensta_2026\travaux_diriges\tp2> mpiexec -n 4 python .\mandelbrot_slave_master.py
Temps du calcul parallÞle (n=4): 1.0702s
Temps de constitution de l'image : 0.0656s
PS C:\Users\lucas\OneDrive\Documentos\Cours_Ensta_2026\travaux_diriges\tp2> mpiexec -n 8 python .\mandelbrot_slave_master.py
Temps du calcul parallÞle (n=8): 0.8526s
Temps de constitution de l'image : 0.1239s
PS C:\Users\lucas\OneDrive\Documentos\Cours_Ensta_2026\travaux_diriges\tp2> 

Q3) 
Cette approche dynamique permet une meilleure répartition de la charge de travail entre les processus, mais vu qu'il y a plus de communications entre le maître et les esclaves,
le temps total peut être légèrement plus élevé que dans une répartition statique, surtout pour un petit nombre de processus. 
Cependant, à mesure que le nombre de processus augmente, l'efficacité de la répartition dynamique devient plus évidente, car elle réduit les temps d'attente des processus inactifs.

'''
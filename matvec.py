from mpi4py import MPI
import numpy as np

dim = 4000 
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


A = np.array([[(i+j) % dim+1. for i in range(dim)] for j in range(dim)])
u = np.array([i+1. for i in range(dim)])

# --- TESTE SERIAL REAL ---
comm.Barrier()
t_start_ser = MPI.Wtime()

if rank == 0:
    v_ser = A.dot(u)

comm.Barrier()
t_end_ser = MPI.Wtime()

t_ser = t_end_ser - t_start_ser
if rank == 0:
    print(f"Serial: {t_ser:.6f}s")

#Question 2a
# Parallelisation par colonnes
Nloc2 = dim // size
local_A2 = A[:, rank*Nloc2 : (rank+1)*Nloc2]
local_v2 = np.zeros(dim)
local_u2 = u[rank*Nloc2 : (rank+1)*Nloc2]

comm.Barrier()
t_start_par2 = MPI.Wtime()

v_part2 = local_A2.dot(local_u2)
comm.Allreduce(v_part2, local_v2, op=MPI.SUM)

comm.Barrier()
t_end_par2 = MPI.Wtime()
t_col = t_end_par2 - t_start_par2
if rank == 0:
    print(f"Parallel columns ({size} proc): {t_col:.6f}s")
    print(f"Difference par rapport a serial: {t_ser - t_col:.6f}s")
# Question 2b
# Test parallelisme MPI de lignes
Nloc = dim // size
local_A = A[rank*Nloc : (rank+1)*Nloc, :]

comm.Barrier()
t_start_par = MPI.Wtime()

v_part = local_A.dot(u)
v_final = np.zeros(dim)
comm.Allgather(v_part, v_final)

comm.Barrier()
t_end_par = MPI.Wtime()
t_line = t_end_par - t_start_par
if rank == 0:
    print(f"Parallel lines ({size} proc): {t_line:.6f}s")
    print(f"Difference par rapport a serial: {t_ser - t_line:.6f}s")


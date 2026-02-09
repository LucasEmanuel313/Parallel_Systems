from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

array_size = 400

if rank == 0:
 
    array = np.random.rand(array_size)
    print(f"Original array (Rank 0): {array[:5]}...")


    buckets = [[] for _ in range(size)]
    

    for value in array:
        
        index = int(value * size)
        if index == size: index -= 1 
        buckets[index].append(np.float64(value))
else:
    buckets = None

local_data = comm.scatter(buckets, root=0)

local_data.sort()

all_sorted_lists = comm.gather(local_data, root=0)

if rank == 0:

    final_array = np.concatenate(all_sorted_lists)
    print(f"Ordered array: {final_array[:5]}...")
    
    print("Is it ordered?", np.all(np.diff(final_array) >= 0))
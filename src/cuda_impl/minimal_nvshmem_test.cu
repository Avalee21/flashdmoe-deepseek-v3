#include "nvshmem_setup.cuh"
#include <unistd.h>

void launch_minimal_test(cudaStream_t stream) {
    int rank = nvshmem_my_pe();
    int world_size = nvshmem_n_pes();

    chdir("/workspace");
    
    printf("Rank %d of %d: NVSHMEM initialized\n", rank, world_size);
    
    // Test 1: Allocate symmetric memory
    int* symmetric_data = (int*)nvshmem_malloc(world_size * sizeof(int));
    
    if (!symmetric_data) {
        printf("Rank %d: nvshmem_malloc failed!\n", rank);
        nvshmem_global_exit(1);
        return;
    }
    
    printf("Rank %d: nvshmem_malloc succeeded, address=%p\n", rank, symmetric_data);
    
    // Test 2: Try to write to symmetric memory
    printf("Rank %d: Attempting to write to symmetric memory...\n", rank);
    symmetric_data[rank] = rank * 100;
    printf("Rank %d: Write succeeded!\n", rank);
    
    nvshmem_barrier_all();
    
    nvshmem_free(symmetric_data);
    
    if (rank == 0) {
        printf("Test passed - NVSHMEM works!\n");
    }
    
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

int main(int argc, char** argv) {
    return nvshmem_setup(argc, argv, launch_minimal_test);
}